// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::PluginMetadata;

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConformanceCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConformanceReport {
    pub plugin: String,
    pub name: String,
    pub vendor: String,
    pub arch: String,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub device_count: u32,
    pub checks: Vec<ConformanceCheck>,
}

impl ConformanceReport {
    pub(crate) fn new(plugin: String, metadata: &PluginMetadata) -> Self {
        Self {
            plugin,
            name: metadata.name.clone(),
            vendor: metadata.vendor.clone(),
            arch: metadata.arch.clone(),
            abi_major: metadata.abi_major,
            abi_minor: metadata.abi_minor,
            device_count: metadata.device_count,
            checks: Vec::new(),
        }
    }

    pub(crate) fn record(&mut self, name: &str, outcome: Result<String, String>) {
        let (passed, detail) = match outcome {
            Ok(detail) => (true, detail),
            Err(detail) => (false, detail),
        };
        self.checks.push(ConformanceCheck {
            name: name.to_string(),
            passed,
            detail,
        });
    }

    pub fn passed(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }

    pub fn failed_count(&self) -> usize {
        self.checks.iter().filter(|check| !check.passed).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata() -> PluginMetadata {
        PluginMetadata {
            name: String::from("kestrel-backend-cpu"),
            plugin_version: String::from("2.3.0"),
            vendor: String::from("cpu"),
            arch: String::from("cpu"),
            abi_major: 1,
            abi_minor: 0,
            device_count: 1,
            feature_mask: 0,
        }
    }

    #[test]
    fn report_counts_passes_and_failures() {
        let mut report = ConformanceReport::new("plugin.dll".to_string(), &metadata());
        assert!(report.passed());
        assert_eq!(report.failed_count(), 0);
        report.record("handshake", Ok(String::from("ok")));
        assert!(report.passed());
        report.record("op.add", Err(String::from("mismatch")));
        assert!(!report.passed());
        assert_eq!(report.failed_count(), 1);
        assert_eq!(report.checks.len(), 2);
        assert!(report.checks[0].passed);
        assert!(!report.checks[1].passed);
        assert_eq!(report.checks[1].detail, "mismatch");
    }

    #[test]
    fn report_serializes_camel_case_header_and_checks() {
        let mut report = ConformanceReport::new("plugin.dll".to_string(), &metadata());
        report.record("handshake", Ok(String::from("valid")));
        let json = serde_json::to_value(&report).expect("serialize report");
        assert_eq!(json["plugin"], "plugin.dll");
        assert_eq!(json["name"], "kestrel-backend-cpu");
        assert_eq!(json["vendor"], "cpu");
        assert_eq!(json["arch"], "cpu");
        assert_eq!(json["abiMajor"], 1);
        assert_eq!(json["abiMinor"], 0);
        assert_eq!(json["deviceCount"], 1);
        assert!(json.get("abi_major").is_none());
        assert!(json.get("device_count").is_none());
        let checks = json["checks"].as_array().expect("checks array");
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0]["name"], "handshake");
        assert_eq!(checks[0]["passed"], true);
        assert_eq!(checks[0]["detail"], "valid");
    }
}
