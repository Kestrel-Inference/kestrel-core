// SPDX-License-Identifier: Apache-2.0

//! Async image decoding with bounded resource use and SSRF protection.
//!
//! `data:image/...;base64,...` URLs are decoded locally; `http`/`https` URLs
//! are fetched with a 30-second timeout, redirects disabled, strict response
//! body limits, and resolution checks that reject non-public IP targets.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::{StreamExt, TryStreamExt};
use kestrel_engine::{MEDIA_KIND_IMAGE, RequestMedia};
use kestrel_model_protocol::{ChatMediaInfo, ChatMediaPlan};
use kestrel_vision::{RgbImage, decode_base64_data_url, decode_image_bytes, fnv1a_64_image};
use reqwest::Url;

use crate::media_parse::ParsedImage;

/// Maximum encoded/compressed payload accepted per image (32 MiB).
pub const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total decoded RGB8 bytes accepted per request (256 MiB).
pub const MAX_REQUEST_DECODED_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of images accepted per request.
pub const MAX_IMAGES_PER_REQUEST: usize = 64;
/// Per-image HTTP timeout.
pub const HTTP_TIMEOUT_SECS: u64 = 30;
const DECODE_CONCURRENCY: usize = 4;

/// One decoded RGB image with content hash and stable media index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub media_index: u32,
    pub image: RgbImage,
    pub content_hash: u64,
    pub width: u32,
    pub height: u32,
}

/// Decodes all parsed images with bounded concurrency and a request-wide RGB
/// allocation budget. Output preserves input image order.
pub async fn decode_parsed_images(images: &[ParsedImage]) -> Result<Vec<DecodedImage>, String> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    if images.len() > MAX_IMAGES_PER_REQUEST {
        return Err(format!(
            "request has {} images; maximum is {MAX_IMAGES_PER_REQUEST}",
            images.len()
        ));
    }
    let budget = Arc::new(AtomicUsize::new(0));
    let owned_images: Vec<ParsedImage> = images.to_vec();
    futures::stream::iter(owned_images.into_iter().enumerate().map(|(index, image)| {
        let budget = Arc::clone(&budget);
        async move {
            let decoded = decode_one(index, &image).await?;
            let reserved = decoded.image.data.len();
            let used = budget
                .fetch_add(reserved, Ordering::SeqCst)
                .saturating_add(reserved);
            if used > MAX_REQUEST_DECODED_BYTES {
                return Err(format!(
                    "decoded image RGB bytes exceed request budget of {MAX_REQUEST_DECODED_BYTES} bytes"
                ));
            }
            Ok(decoded)
        }
    }))
    .buffered(DECODE_CONCURRENCY)
    .try_collect()
    .await
}

async fn decode_one(index: usize, parsed: &ParsedImage) -> Result<DecodedImage, String> {
    let media_index = u32::try_from(index).map_err(|_| "image index does not fit in u32")?;
    let bytes = if parsed
        .url
        .trim_start()
        .to_ascii_lowercase()
        .starts_with("data:")
    {
        if parsed.url.len() > MAX_IMAGE_PAYLOAD_BYTES.saturating_mul(2) {
            return Err(format!(
                "image[{index}] data URL exceeds payload limit {MAX_IMAGE_PAYLOAD_BYTES}"
            ));
        }
        let (_mime, payload) = decode_base64_data_url(&parsed.url)
            .map_err(|error| format!("image[{index}] data URL decode failed: {error}"))?;
        if payload.len() > MAX_IMAGE_PAYLOAD_BYTES {
            return Err(format!(
                "image[{index}] payload {} bytes exceeds limit {MAX_IMAGE_PAYLOAD_BYTES}",
                payload.len()
            ));
        }
        payload
    } else {
        fetch_remote_image(index, &parsed.url).await?
    };
    let image = decode_image_bytes(&bytes, None)
        .map_err(|error| format!("image[{index}] decode failed: {error}"))?;
    let width = u32::try_from(image.width).map_err(|_| "image width does not fit in u32")?;
    let height = u32::try_from(image.height).map_err(|_| "image height does not fit in u32")?;
    let content_hash = fnv1a_64_image(&image);
    Ok(DecodedImage {
        media_index,
        image,
        content_hash,
        width,
        height,
    })
}

async fn fetch_remote_image(index: usize, raw_url: &str) -> Result<Vec<u8>, String> {
    let url =
        Url::parse(raw_url).map_err(|error| format!("image[{index}] invalid URL: {error}"))?;
    validate_http_url(&url).map_err(|error| format!("image[{index}] {error}"))?;
    let host = url
        .host_str()
        .ok_or_else(|| format!("image[{index}] URL is missing a host"))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| format!("image[{index}] URL has no usable port"))?;
    resolve_public_addresses(host, port)
        .await
        .map_err(|error| format!("image[{index}] {error}"))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|error| format!("image[{index}] failed to build HTTP client: {error}"))?;
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|error| format!("image[{index}] fetch failed: {error}"))?;
    if response.status().is_redirection() {
        return Err(format!("image[{index}] redirects are not allowed"));
    }
    if !response.status().is_success() {
        return Err(format!(
            "image[{index}] fetch returned HTTP status {}",
            response.status()
        ));
    }
    if let Some(length) = response.content_length()
        && length > MAX_IMAGE_PAYLOAD_BYTES as u64
    {
        return Err(format!(
            "image[{index}] content length {length} exceeds payload limit {MAX_IMAGE_PAYLOAD_BYTES}"
        ));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("image[{index}] body read failed: {error}"))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_IMAGE_PAYLOAD_BYTES {
            return Err(format!(
                "image[{index}] payload exceeds limit {MAX_IMAGE_PAYLOAD_BYTES} bytes"
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Validates scheme, absence of URL credentials, and literal-IP targets.
pub fn validate_http_url(url: &Url) -> Result<(), String> {
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("only http and https image URLs are supported".to_string());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("image URL must not contain credentials".to_string());
    }
    let host = url
        .host_str()
        .filter(|host| !host.is_empty())
        .ok_or_else(|| "image URL is missing a host".to_string())?;
    let host = strip_ipv6_brackets(host);
    if let Ok(ip) = host.parse::<IpAddr>()
        && !is_public_ip(ip)
    {
        return Err(format!("image URL target {ip} is not a public address"));
    }
    Ok(())
}

/// Resolves a hostname and rejects any non-public address (fail closed).
/// Any explicit port is allowed as long as the resolved target is public.
pub async fn resolve_public_addresses(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    let host = strip_ipv6_brackets(host);
    if let Ok(ip) = host.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err(format!("target {ip} is not a public address"));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    if host.is_empty() {
        return Err("image URL is missing a host".to_string());
    }
    let addresses = tokio::net::lookup_host((host, port))
        .await
        .map_err(|error| format!("failed to resolve host {host:?}: {error}"))?
        .collect::<Vec<_>>();
    if addresses.is_empty() {
        return Err(format!("host {host:?} resolved to no addresses"));
    }
    for address in &addresses {
        if !is_public_ip(address.ip()) {
            return Err(format!(
                "host {host:?} resolved to non-public address {}",
                address.ip()
            ));
        }
    }
    Ok(addresses)
}

fn strip_ipv6_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
}

/// SSRF classifier: true only for globally routable IPv4/IPv6 addresses.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ipv4) => is_public_ipv4(ipv4),
        IpAddr::V6(ipv6) => is_public_ipv6(ipv6),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    if ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_documentation()
    {
        return false;
    }
    let octets = ip.octets();
    if octets[0] == 0 || octets[0] >= 240 {
        return false;
    }
    if octets[0] == 100 && (64..=127).contains(&octets[1]) {
        return false;
    }
    if octets[0] == 198 && (18..=19).contains(&octets[1]) {
        return false;
    }
    if octets[0] == 192 && octets[1] == 0 && octets[2] == 0 {
        return false;
    }
    true
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_loopback() || ip.is_multicast() {
        return false;
    }
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_public_ipv4(mapped);
    }
    let segments = ip.segments();
    if (segments[0] & 0xfe00) == 0xfc00 {
        return false; // unique local fc00::/7
    }
    if (segments[0] & 0xffc0) == 0xfe80 {
        return false; // link-local fe80::/10
    }
    if (segments[0] & 0xffc0) == 0xfec0 {
        return false; // site-local fec0::/10
    }
    if segments[0] == 0x2001 && segments[1] == 0x0db8 {
        return false; // documentation 2001:db8::/32
    }
    if segments[0] == 0x2001 && segments[1] == 0 {
        return false; // Teredo 2001::/32
    }
    if segments[0] == 0x0100 && segments[1] == 0 && segments[2] == 0 && segments[3] == 0 {
        return false; // discard 100::/64
    }
    if segments[0] == 0 {
        return false; // reserved/compatible space
    }
    true
}

/// Builds model-module media descriptors for decoded images.
pub fn media_infos(decoded: &[DecodedImage]) -> Vec<ChatMediaInfo> {
    decoded
        .iter()
        .map(|decoded| ChatMediaInfo {
            media_index: decoded.media_index,
            kind: MEDIA_KIND_IMAGE,
            width: decoded.width,
            height: decoded.height,
            frame_count: 1,
            content_hash: decoded.content_hash,
        })
        .collect()
}

/// Pairs validated media plans with decoded pixels into engine request media.
pub fn build_request_media(
    plans: &[ChatMediaPlan],
    decoded: Vec<DecodedImage>,
) -> Result<Vec<RequestMedia>, String> {
    if plans.len() != decoded.len() {
        return Err(format!(
            "cannot pair {} media plans with {} decoded images",
            plans.len(),
            decoded.len()
        ));
    }
    let mut remaining: Vec<Option<DecodedImage>> = decoded.into_iter().map(Some).collect();
    let mut media = Vec::with_capacity(plans.len());
    for plan in plans {
        let position = remaining
            .iter()
            .position(|candidate| {
                candidate
                    .as_ref()
                    .is_some_and(|image| image.media_index == plan.media_index)
            })
            .ok_or_else(|| format!("no decoded image for media_index {}", plan.media_index))?;
        let decoded = remaining[position]
            .take()
            .ok_or_else(|| format!("decoded image {} used twice", plan.media_index))?;
        media.push(RequestMedia {
            media_index: plan.media_index,
            kind: MEDIA_KIND_IMAGE,
            width: decoded.width,
            height: decoded.height,
            frame_count: 1,
            content_hash: decoded.content_hash,
            grid_t: plan.grid_t,
            grid_h: plan.grid_h,
            grid_w: plan.grid_w,
            token_offset: plan.token_offset,
            token_count: plan.token_count,
            pixels: decoded.image.data,
            visual_token_positions: plan.visual_token_positions.clone(),
        });
    }
    Ok(media)
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use kestrel_model_protocol::{ChatMediaInfo, ChatMediaPlan};
    use serde_json::json;

    use super::{
        MAX_IMAGES_PER_REQUEST, build_request_media, decode_parsed_images, is_public_ip,
        media_infos, validate_http_url,
    };
    use crate::media_parse::{ParsedImage, VisionPixelBounds, parse_chat_media};
    use reqwest::Url;

    #[test]
    fn ssrf_ip_classifier_rejects_non_public_ranges() {
        for public in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2001:4860:4860::8888",
            "2606:4700:4700::1111",
            "::ffff:8.8.8.8",
        ] {
            assert!(
                is_public_ip(public.parse().expect("ip")),
                "{public} should be public"
            );
        }
        for private in [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.1.1",
            "172.16.0.1",
            "192.168.1.1",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fe80::1",
            "fc00::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:127.0.0.1",
        ] {
            assert!(
                !is_public_ip(private.parse().expect("ip")),
                "{private} should be rejected"
            );
        }
    }

    #[test]
    fn url_validation_rejects_credentials_schemes_and_private_targets() {
        validate_http_url(&Url::parse("https://example.com/a.png").expect("url")).expect("public");
        for bad in [
            "http://user:pass@example.com/a.png",
            "ftp://example.com/a.png",
            "file:///tmp/a.png",
            "http://127.0.0.1/a.png",
            "http://[::1]/a.png",
            "http://192.168.0.2/a.png",
        ] {
            assert!(
                validate_http_url(&Url::parse(bad).expect("url")).is_err(),
                "{bad} should be rejected"
            );
        }
    }

    #[tokio::test]
    async fn decodes_data_url_ppm_and_builds_request_media() {
        let ppm = b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00";
        let encoded = base64::engine::general_purpose::STANDARD.encode(ppm);
        let url = format!("data:image/x-portable-pixmap;base64,{encoded}");
        let request = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }]
        });
        let parsed = parse_chat_media(request.as_object().expect("object")).expect("parse");
        assert_eq!(parsed.images.len(), 1);
        let decoded = decode_parsed_images(&parsed.images).await.expect("decode");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].width, 2);
        assert_eq!(decoded[0].height, 1);
        assert_eq!(decoded[0].image.data, vec![255, 0, 0, 0, 255, 0]);
        let infos = media_infos(&decoded);
        assert_eq!(
            infos,
            vec![ChatMediaInfo {
                media_index: 0,
                kind: 0,
                width: 2,
                height: 1,
                frame_count: 1,
                content_hash: decoded[0].content_hash,
            }]
        );
        let plans = [ChatMediaPlan {
            media_index: 0,
            kind: 0,
            token_offset: 0,
            token_count: 3,
            grid_t: 1,
            grid_h: 1,
            grid_w: 1,
            visual_token_positions: vec![1],
        }];
        let media = build_request_media(&plans, decoded).expect("build request media");
        assert_eq!(media.len(), 1);
        assert_eq!(media[0].pixels, vec![255, 0, 0, 0, 255, 0]);
        assert_eq!(media[0].token_count, 3);
        assert_eq!(media[0].visual_token_positions, vec![1]);
    }

    #[tokio::test]
    async fn rejects_private_remote_targets_and_too_many_images() {
        let parsed = ParsedImage {
            url: "http://127.0.0.1/a.png".to_string(),
            bounds: VisionPixelBounds::default(),
        };
        let error = decode_parsed_images(&[parsed])
            .await
            .expect_err("loopback target must fail");
        assert!(error.contains("not a public address"), "{error}");

        let image = ParsedImage {
            url: "data:image/png;base64,AAAA".to_string(),
            bounds: VisionPixelBounds::default(),
        };
        let too_many = vec![image; MAX_IMAGES_PER_REQUEST + 1];
        let error = decode_parsed_images(&too_many)
            .await
            .expect_err("too many images must fail");
        assert!(error.contains("maximum"), "{error}");
        assert!(decode_parsed_images(&[]).await.expect("empty").is_empty());
    }
}
