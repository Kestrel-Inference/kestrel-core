// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_FEATURE_PINNED_HOST;

use crate::harness::{
    allocate, check_bytes_equal, download_buffer, open_session, sync, upload_bytes,
};

pub(crate) fn lifecycle_memory(plugin: &Plugin) -> Result<String, String> {
    let (context, stream) = open_session(plugin)?;
    verify_device_copies(&context, &stream)?;
    verify_pinned_host(&context, &stream)?;
    let elapsed_ns = verify_events(&context, &stream)?;
    verify_second_stream_and_context(plugin, &context)?;
    let cycles = 3usize;
    verify_create_destroy_cycles(plugin, cycles)?;
    verify_nested_raii_drops(plugin)?;
    Ok(format!(
        "copy/memset/d2d/pinned-host/events OK; elapsed_ns={elapsed_ns}; {cycles} create/destroy cycles"
    ))
}

pub(crate) fn lifecycle_fanout(plugin: &Plugin) -> Result<String, String> {
    let caps = plugin
        .device_caps(0)
        .map_err(|error| format!("fanout device_caps(0) failed: {error}"))?;
    let pinned_host = caps.has_feature(KESTREL_FEATURE_PINNED_HOST);
    let concurrent = 2usize;
    let churn_cycles = 4usize;

    let contexts: Vec<Context> = (0..concurrent)
        .map(|index| {
            plugin
                .open_context(0)
                .map_err(|error| format!("fanout context {index} open failed: {error}"))
        })
        .collect::<Result<_, _>>()?;
    for (index, context) in contexts.iter().enumerate() {
        exercise_fanout_context(context, index, pinned_host)?;
    }
    drop(contexts);

    for cycle in 0..churn_cycles {
        let context = plugin
            .open_context(0)
            .map_err(|error| format!("churn cycle {cycle} open_context failed: {error}"))?;
        exercise_fanout_context(&context, 100 + cycle, pinned_host)
            .map_err(|error| format!("churn cycle {cycle}: {error}"))?;
    }
    let (context, stream) = open_session(plugin)?;
    let payload = b"post-churn";
    let buffer = upload_bytes(&context, &stream, payload)?;
    let read_back = download_buffer(&context, &stream, &buffer)?;
    check_bytes_equal(&read_back, payload, "post-churn copy")?;
    Ok(format!(
        "{concurrent} concurrent contexts x 2 streams/2 events + {churn_cycles} churn cycles + offset copies OK (pinned_host={pinned_host})"
    ))
}

fn exercise_fanout_context(ctx: &Context, index: usize, pinned_host: bool) -> Result<(), String> {
    let streams: Vec<Stream> = (0..2)
        .map(|stream_index| {
            ctx.create_stream().map_err(|error| {
                format!("fanout context {index} stream {stream_index} create failed: {error}")
            })
        })
        .collect::<Result<_, _>>()?;
    let events: Vec<kestrel_backend::Event> = (0..2)
        .map(|event_index| {
            ctx.create_event().map_err(|error| {
                format!("fanout context {index} event {event_index} create failed: {error}")
            })
        })
        .collect::<Result<_, _>>()?;
    for (stream_index, stream) in streams.iter().enumerate() {
        exercise_stream_offsets(ctx, stream, index, stream_index)?;
    }
    events[0]
        .record(&streams[0])
        .map_err(|error| format!("fanout context {index} start event record failed: {error}"))?;
    sync(&streams[0])?;
    events[1]
        .record(&streams[0])
        .map_err(|error| format!("fanout context {index} end event record failed: {error}"))?;
    sync(&streams[0])?;
    streams[1]
        .wait_event(&events[1])
        .map_err(|error| format!("fanout context {index} wait_event failed: {error}"))?;
    let _elapsed_ns = events[0]
        .elapsed_ns(&events[1])
        .map_err(|error| format!("fanout context {index} elapsed_ns failed: {error}"))?;
    if pinned_host {
        exercise_pinned_host_offset(ctx, &streams[0], index)?;
    }
    Ok(())
}

fn exercise_stream_offsets(
    ctx: &Context,
    stream: &Stream,
    context_index: usize,
    stream_index: usize,
) -> Result<(), String> {
    let seed = u8::try_from(
        context_index
            .wrapping_mul(37)
            .wrapping_add(stream_index.wrapping_mul(19))
            % 200,
    )
    .map_err(|_| String::from("fanout seed exceeds u8"))?;
    let patch: Vec<u8> = (0..8u8).map(|offset| seed.wrapping_add(offset)).collect();
    let label = format!("context {context_index} stream {stream_index}");
    let buffer = upload_bytes(ctx, stream, &[0u8; 32])?;
    ctx.copy_h2d(stream, &patch, &buffer, 4)
        .map_err(|error| format!("{label} offset copy_h2d failed: {error}"))?;
    sync(stream)?;
    let mut read_patch = [0u8; 8];
    ctx.copy_d2h(stream, &buffer, 4, &mut read_patch)
        .map_err(|error| format!("{label} offset copy_d2h failed: {error}"))?;
    sync(stream)?;
    check_bytes_equal(&read_patch, &patch, &format!("{label} offset h2d/d2h"))?;

    let target = upload_bytes(ctx, stream, &[0u8; 16])?;
    ctx.copy_d2d(stream, &target, 4, &buffer, 4, 8)
        .map_err(|error| format!("{label} offset copy_d2d failed: {error}"))?;
    sync(stream)?;
    let mut read_target = [0u8; 8];
    ctx.copy_d2h(stream, &target, 4, &mut read_target)
        .map_err(|error| format!("{label} offset d2h failed: {error}"))?;
    sync(stream)?;
    check_bytes_equal(&read_target, &patch, &format!("{label} offset d2d"))?;

    ctx.memset_bytes(stream, &target, 12, 0x5A, 4)
        .map_err(|error| format!("{label} offset memset failed: {error}"))?;
    sync(stream)?;
    let mut read_memset = [0u8; 4];
    ctx.copy_d2h(stream, &target, 12, &mut read_memset)
        .map_err(|error| format!("{label} memset d2h failed: {error}"))?;
    sync(stream)?;
    check_bytes_equal(&read_memset, &[0x5A; 4], &format!("{label} offset memset"))?;
    Ok(())
}

fn exercise_pinned_host_offset(
    ctx: &Context,
    stream: &Stream,
    context_index: usize,
) -> Result<(), String> {
    let seed = u8::try_from(context_index.wrapping_mul(13) % 200)
        .map_err(|_| String::from("pinned host seed exceeds u8"))?;
    let mut host = ctx.alloc_pinned_host(16).map_err(|error| {
        format!("fanout context {context_index} alloc_pinned_host failed: {error}")
    })?;
    for (byte, value) in host.as_mut_slice().iter_mut().zip((0..=u8::MAX).cycle()) {
        *byte = seed.wrapping_add(value);
    }
    let device = allocate(ctx, 24)?;
    ctx.copy_h2d(stream, host.as_slice(), &device, 4)
        .map_err(|error| {
            format!("fanout context {context_index} pinned copy_h2d failed: {error}")
        })?;
    sync(stream)?;
    let mut host_back = ctx.alloc_pinned_host(16).map_err(|error| {
        format!("fanout context {context_index} second pinned alloc failed: {error}")
    })?;
    ctx.copy_d2h(stream, &device, 4, host_back.as_mut_slice())
        .map_err(|error| {
            format!("fanout context {context_index} pinned copy_d2h failed: {error}")
        })?;
    sync(stream)?;
    check_bytes_equal(
        host_back.as_slice(),
        host.as_slice(),
        &format!("fanout context {context_index} pinned host offset copy"),
    )
}

fn verify_device_copies(ctx: &Context, stream: &Stream) -> Result<(), String> {
    let pattern: Vec<u8> = (0..32u8)
        .map(|value| value.wrapping_mul(7).wrapping_add(3))
        .collect();
    let buffer = upload_bytes(ctx, stream, &pattern)?;
    let read_back = download_buffer(ctx, stream, &buffer)?;
    check_bytes_equal(&read_back, &pattern, "h2d/d2h pattern")?;

    ctx.memset_bytes(stream, &buffer, 8, 0xAB, 12)
        .map_err(|error| format!("memset_bytes failed: {error}"))?;
    sync(stream)?;
    let after_memset = download_buffer(ctx, stream, &buffer)?;
    let mut expected_memset = pattern.clone();
    expected_memset
        .get_mut(8..20)
        .ok_or_else(|| String::from("memset expected range unavailable"))?
        .fill(0xAB);
    check_bytes_equal(&after_memset, &expected_memset, "memset_bytes slice")?;

    let patch = pattern
        .get(0..8)
        .ok_or_else(|| String::from("offset patch range unavailable"))?;
    let offset_buffer = upload_bytes(ctx, stream, &[0u8; 24])?;
    ctx.copy_h2d(stream, patch, &offset_buffer, 4)
        .map_err(|error| format!("offset copy_h2d failed: {error}"))?;
    sync(stream)?;
    let mut offset_read_back = [0u8; 8];
    ctx.copy_d2h(stream, &offset_buffer, 4, &mut offset_read_back)
        .map_err(|error| format!("offset copy_d2h failed: {error}"))?;
    sync(stream)?;
    check_bytes_equal(&offset_read_back, patch, "offset h2d/d2h roundtrip")?;
    let offset_contents = download_buffer(ctx, stream, &offset_buffer)?;
    let mut expected_offset = [0u8; 24];
    expected_offset
        .get_mut(4..12)
        .ok_or_else(|| String::from("offset expected range unavailable"))?
        .copy_from_slice(patch);
    check_bytes_equal(&offset_contents, &expected_offset, "offset h2d contents")?;

    let move_buffer = upload_bytes(ctx, stream, &pattern)?;
    ctx.copy_d2d(stream, &move_buffer, 4, &move_buffer, 0, 16)
        .map_err(|error| format!("copy_d2d overlapping failed: {error}"))?;
    sync(stream)?;
    let moved = download_buffer(ctx, stream, &move_buffer)?;
    let mut expected_moved = pattern.clone();
    let source = pattern
        .get(0..16)
        .ok_or_else(|| String::from("d2d source range unavailable"))?;
    expected_moved
        .get_mut(4..20)
        .ok_or_else(|| String::from("d2d destination range unavailable"))?
        .copy_from_slice(source);
    check_bytes_equal(&moved, &expected_moved, "copy_d2d overlapping")?;

    let offset = move_buffer.len();
    let empty: [u8; 0] = [];
    ctx.copy_h2d(stream, &empty, &move_buffer, offset)
        .map_err(|error| format!("zero-byte copy_h2d failed: {error}"))?;
    let mut empty_out: [u8; 0] = [];
    ctx.copy_d2h(stream, &move_buffer, offset, &mut empty_out)
        .map_err(|error| format!("zero-byte copy_d2h failed: {error}"))?;
    ctx.copy_d2d(stream, &move_buffer, 3, &move_buffer, 3, 0)
        .map_err(|error| format!("zero-byte copy_d2d failed: {error}"))?;
    ctx.memset_bytes(stream, &move_buffer, offset, 0, 0)
        .map_err(|error| format!("zero-byte memset_bytes failed: {error}"))?;
    sync(stream)?;
    Ok(())
}

fn verify_pinned_host(ctx: &Context, stream: &Stream) -> Result<(), String> {
    let mut host = ctx
        .alloc_pinned_host(16)
        .map_err(|error| format!("alloc_pinned_host(16) failed: {error}"))?;
    if host.len() != 16 {
        return Err(format!("pinned host length {} != 16", host.len()));
    }
    let pattern: Vec<u8> = (0..16u8)
        .map(|value| value.wrapping_mul(13).wrapping_add(5))
        .collect();
    host.as_mut_slice().copy_from_slice(&pattern);
    check_bytes_equal(host.as_slice(), &pattern, "pinned host slice write/read")?;

    let device = allocate(ctx, 16)?;
    ctx.copy_h2d(stream, host.as_slice(), &device, 0)
        .map_err(|error| format!("pinned host copy_h2d failed: {error}"))?;
    sync(stream)?;
    let mut host_back = ctx
        .alloc_pinned_host(16)
        .map_err(|error| format!("second alloc_pinned_host(16) failed: {error}"))?;
    ctx.copy_d2h(stream, &device, 0, host_back.as_mut_slice())
        .map_err(|error| format!("pinned host copy_d2h failed: {error}"))?;
    sync(stream)?;
    check_bytes_equal(
        host_back.as_slice(),
        &pattern,
        "pinned host h2d/d2h roundtrip",
    )?;
    Ok(())
}

fn verify_events(ctx: &Context, stream: &Stream) -> Result<u64, String> {
    let start = ctx
        .create_event()
        .map_err(|error| format!("event_create(start) failed: {error}"))?;
    let end = ctx
        .create_event()
        .map_err(|error| format!("event_create(end) failed: {error}"))?;
    start
        .record(stream)
        .map_err(|error| format!("event start record failed: {error}"))?;
    sync(stream)?;
    end.record(stream)
        .map_err(|error| format!("event end record failed: {error}"))?;
    sync(stream)?;
    stream
        .wait_event(&end)
        .map_err(|error| format!("stream.wait_event failed: {error}"))?;
    start
        .elapsed_ns(&end)
        .map_err(|error| format!("event.elapsed_ns failed: {error}"))
}

fn verify_second_stream_and_context(plugin: &Plugin, ctx: &Context) -> Result<(), String> {
    let second_stream = ctx
        .create_stream()
        .map_err(|error| format!("second stream_create failed: {error}"))?;
    let payload = b"second-stream";
    let buffer = upload_bytes(ctx, &second_stream, payload)?;
    let read_back = download_buffer(ctx, &second_stream, &buffer)?;
    check_bytes_equal(&read_back, payload, "second stream copy")?;

    let (second_context, second_context_stream) = open_session(plugin)?;
    let payload = b"second-context";
    let buffer = upload_bytes(&second_context, &second_context_stream, payload)?;
    let read_back = download_buffer(&second_context, &second_context_stream, &buffer)?;
    check_bytes_equal(&read_back, payload, "second context copy")?;
    Ok(())
}

fn verify_create_destroy_cycles(plugin: &Plugin, cycles: usize) -> Result<(), String> {
    for cycle in 0..cycles {
        let (ctx, stream) =
            open_session(plugin).map_err(|error| format!("cycle {cycle}: {error}"))?;
        let event = ctx
            .create_event()
            .map_err(|error| format!("cycle {cycle} event_create failed: {error}"))?;
        let fill = if cycle % 2 == 0 { 0xA5 } else { 0x5A };
        let pattern = [fill; 8];
        let buffer = upload_bytes(&ctx, &stream, &pattern)
            .map_err(|error| format!("cycle {cycle}: {error}"))?;
        let read_back = download_buffer(&ctx, &stream, &buffer)
            .map_err(|error| format!("cycle {cycle}: {error}"))?;
        check_bytes_equal(&read_back, &pattern, &format!("cycle {cycle} copy"))?;
        event
            .record(&stream)
            .map_err(|error| format!("cycle {cycle} event_record failed: {error}"))?;
        sync(&stream)?;
    }
    Ok(())
}

fn verify_nested_raii_drops(plugin: &Plugin) -> Result<(), String> {
    let ctx = plugin
        .open_context(0)
        .map_err(|error| format!("raii open_context(0) failed: {error}"))?;
    {
        let stream = ctx
            .create_stream()
            .map_err(|error| format!("nested stream_create failed: {error}"))?;
        let payload = b"nested-scope";
        let buffer = upload_bytes(&ctx, &stream, payload)?;
        let read_back = download_buffer(&ctx, &stream, &buffer)?;
        check_bytes_equal(&read_back, payload, "nested scope copy")?;
    }
    let buffer = allocate(&ctx, 16)?;
    let stream = ctx
        .create_stream()
        .map_err(|error| format!("out-of-order stream_create failed: {error}"))?;
    let event = ctx
        .create_event()
        .map_err(|error| format!("out-of-order event_create failed: {error}"))?;
    drop(stream);
    drop(ctx);
    drop(event);
    drop(buffer);
    Ok(())
}
