// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use kestrel_engine::StageBackend;

pub(crate) enum StageSelection {
    Single(StageBackend),
    Stages(Vec<StageBackend>),
}

pub(crate) fn resolve_stage_selection(
    plugin: Option<&Path>,
    stage_plugins: &[String],
    device_index: u32,
) -> Result<StageSelection> {
    if !stage_plugins.is_empty() && device_index != 0 {
        bail!("--device-index cannot be used with --stage-plugin");
    }
    match (plugin, stage_plugins.is_empty()) {
        (Some(path), true) => Ok(StageSelection::Single(StageBackend {
            plugin_path: path.to_path_buf(),
            device_index,
        })),
        (None, false) => Ok(StageSelection::Stages(parse_stage_plugins(stage_plugins)?)),
        _ => bail!("exactly one of --plugin or --stage-plugin must be provided"),
    }
}

pub(crate) fn parse_stage_plugins(specs: &[String]) -> Result<Vec<StageBackend>> {
    specs
        .iter()
        .map(|spec| parse_stage_backend_spec(spec))
        .collect()
}

pub(crate) fn parse_stage_backend_spec(spec: &str) -> Result<StageBackend> {
    if spec.trim().is_empty() {
        bail!("stage plugin spec must not be empty");
    }
    let device_suffix = spec.rsplit_once('@').filter(|(_, suffix)| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
    });
    match device_suffix {
        Some((path, suffix)) => {
            if path.trim().is_empty() {
                bail!("stage plugin path must not be empty in spec: {spec}");
            }
            let device_index = suffix
                .parse::<u32>()
                .with_context(|| format!("invalid device index in stage plugin spec: {spec}"))?;
            Ok(StageBackend {
                plugin_path: PathBuf::from(path),
                device_index,
            })
        }
        None => Ok(StageBackend {
            plugin_path: PathBuf::from(spec),
            device_index: 0,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use kestrel_engine::StageBackend;

    use super::{StageSelection, parse_stage_backend_spec, resolve_stage_selection};

    #[test]
    fn parses_stage_backend_spec_paths_and_device_indices() {
        let cases = [
            ("plugin.dll", "plugin.dll", 0),
            ("plugin.dll@0", "plugin.dll", 0),
            ("plugin.dll@3", "plugin.dll", 3),
            (r"C:\plugins\ref.dll@1", r"C:\plugins\ref.dll", 1),
            (r"\\?\C:\plugins\ref.dll@2", r"\\?\C:\plugins\ref.dll", 2),
            ("dir@beta/plugin.dll", "dir@beta/plugin.dll", 0),
            ("plugin@v2.dll@4", "plugin@v2.dll", 4),
        ];
        for (spec, expected_path, expected_device) in cases {
            let parsed = parse_stage_backend_spec(spec)
                .unwrap_or_else(|error| panic!("parse stage spec {spec:?}: {error}"));
            assert_eq!(
                parsed.plugin_path,
                PathBuf::from(expected_path),
                "path mismatch for {spec:?}"
            );
            assert_eq!(
                parsed.device_index, expected_device,
                "device mismatch for {spec:?}"
            );
        }
    }

    #[test]
    fn rejects_invalid_stage_backend_specs() {
        for spec in ["", "   ", "@0", " @1", "plugin.dll@4294967296"] {
            assert!(
                parse_stage_backend_spec(spec).is_err(),
                "expected stage spec {spec:?} to be rejected"
            );
        }
    }

    #[test]
    fn resolve_stage_selection_requires_exactly_one_mode() {
        let plugin = PathBuf::from("plugin.dll");
        let specs = vec!["stage.dll@1".to_string()];
        let single = resolve_stage_selection(Some(&plugin), &[], 0).expect("single selection");
        assert!(matches!(
            single,
            StageSelection::Single(backend)
                if backend == StageBackend {
                    plugin_path: plugin.clone(),
                    device_index: 0,
                }
        ));
        match resolve_stage_selection(None, &specs, 0).expect("stage selection") {
            StageSelection::Stages(backends) => assert_eq!(
                backends,
                vec![StageBackend {
                    plugin_path: PathBuf::from("stage.dll"),
                    device_index: 1,
                }]
            ),
            StageSelection::Single(_) => panic!("expected stages selection"),
        }
        assert!(resolve_stage_selection(None, &[], 0).is_err());
        assert!(resolve_stage_selection(Some(&plugin), &specs, 0).is_err());
    }

    #[test]
    fn single_stage_selection_applies_device_index_and_rejects_stage_conflict() {
        let plugin = PathBuf::from("plugin.dll");
        match resolve_stage_selection(Some(&plugin), &[], 3).expect("single device selection") {
            StageSelection::Single(backend) => {
                assert_eq!(backend.plugin_path, plugin);
                assert_eq!(backend.device_index, 3);
            }
            StageSelection::Stages(_) => panic!("expected single selection"),
        }
        let specs = vec!["stage.dll@1".to_string()];
        let error = resolve_stage_selection(None, &specs, 1)
            .err()
            .expect("device index with stage plugins must fail");
        assert!(
            error.to_string().contains("--device-index"),
            "unexpected error: {error:#}"
        );
    }
}
