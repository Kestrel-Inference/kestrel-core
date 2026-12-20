// SPDX-License-Identifier: Apache-2.0

use crate::types::EngineError;
use serde_json::{Map, Value};
use std::sync::Mutex;

#[derive(Clone, Copy, Default)]
struct Quota {
    ram: u64,
    ssd: u64,
}

static LIVE: Mutex<Quota> = Mutex::new(Quota { ram: 0, ssd: 0 });

pub(crate) struct Lease<'a> {
    ledger: &'a Mutex<Quota>,
    held: Quota,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut used = self.ledger.lock().unwrap_or_else(|err| err.into_inner());
        used.ram -= self.held.ram;
        used.ssd -= self.held.ssd;
    }
}

fn reserve(ledger: &Mutex<Quota>, limits: Quota, held: Quota) -> Result<Lease<'_>, EngineError> {
    let mut used = ledger.lock().unwrap_or_else(|err| err.into_inner());
    let check = |tier: &str, current: u64, request: u64, limit: u64| {
        current.checked_add(request).filter(|&n| n <= limit).ok_or_else(||
            EngineError::InvalidArgument(format!(
                "{tier} backing: {current} MiB reserved + {request} MiB requested exceeds {limit} MiB"
            )))
    };
    *used = Quota {
        ram: check("RAM", used.ram, held.ram, limits.ram)?,
        ssd: check("SSD", used.ssd, held.ssd, limits.ssd)?,
    };
    Ok(Lease { ledger, held })
}

fn quota(
    options: &mut Map<String, Value>,
    env: &str,
    key: &str,
) -> Result<(u64, u64), EngineError> {
    let invalid =
        || EngineError::InvalidArgument(format!("{env} and {key} require unsigned MiB values"));
    let parse = |s: &str| {
        s.parse::<u64>()
            .ok()
            .filter(|&n| n <= u64::MAX >> 20)
            .ok_or_else(invalid)
    };
    let limit = std::env::var_os(env)
        .map(|raw| parse(raw.to_str().ok_or_else(invalid)?))
        .transpose()?;
    let request = match options.get(key) {
        Some(Value::String(raw)) => parse(raw)?,
        Some(value) => value
            .as_u64()
            .filter(|&n| n <= u64::MAX >> 20)
            .ok_or_else(invalid)?,
        None => match limit {
            Some(cap) => {
                options.insert(key.to_owned(), Value::from(cap));
                cap
            }
            None => 0,
        },
    };
    Ok((limit.unwrap_or(u64::MAX), request))
}

pub(crate) fn admit(options: &mut Map<String, Value>) -> Result<Lease<'static>, EngineError> {
    let (ram, ram_request) = quota(options, "KESTREL_TIER_RAM_MB", "tierRamMb")?;
    let (ssd, ssd_request) = quota(options, "KESTREL_TIER_SSD_MB", "tierSsdMb")?;
    reserve(
        &LIVE,
        Quota { ram, ssd },
        Quota {
            ram: ram_request,
            ssd: ssd_request,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_admission_does_not_consume_either_tier() {
        let ledger = Mutex::new(Quota::default());
        let limits = Quota { ram: 8, ssd: 16 };
        let first = reserve(&ledger, limits, Quota { ram: 6, ssd: 10 }).unwrap();
        assert!(reserve(&ledger, limits, Quota { ram: 2, ssd: 7 }).is_err());
        let second = reserve(&ledger, limits, Quota { ram: 2, ssd: 6 }).unwrap();
        assert!(reserve(&ledger, limits, Quota { ram: 1, ssd: 0 }).is_err());
        drop((first, second));
        assert!(reserve(&ledger, limits, limits).is_ok());
    }

    #[test]
    fn zero_is_a_limit_and_overflow_is_rejected() {
        let ledger = Mutex::new(Quota::default());
        let large = Quota {
            ram: u64::MAX,
            ssd: 0,
        };
        let _full = reserve(&ledger, large, large).unwrap();
        assert!(reserve(&ledger, large, Quota { ram: 1, ssd: 0 }).is_err());
        assert!(reserve(&ledger, large, Quota { ram: 0, ssd: 1 }).is_err());
    }
}
