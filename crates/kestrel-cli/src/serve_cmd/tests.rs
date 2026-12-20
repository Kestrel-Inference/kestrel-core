use std::path::PathBuf;

use clap::Parser;
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_engine::StageBackend;
use kestrel_serve::SchedulePolicy;
use serde_json::Value;

use super::build_serve_config;
use crate::cli_args::{Cli, Commands, ServeArgs};

fn serve_args(argv: &[&str]) -> ServeArgs {
    let cli = Cli::try_parse_from(argv).expect("parse CLI arguments");
    match cli.command {
        Commands::Serve(args) => args,
        Commands::Conformance(_)
        | Commands::Doctor(_)
        | Commands::Generate(_)
        | Commands::Plan(_) => {
            panic!("expected serve command")
        }
    }
}

fn model_option<'a>(config: &'a kestrel_engine::EngineConfig, key: &str) -> Option<&'a Value> {
    config.model_options.get(key)
}

#[test]
fn build_serve_config_maps_defaults() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
    ]);
    let config = build_serve_config(&args).expect("valid serve config");
    assert_eq!(
        config.stage_backends,
        vec![StageBackend {
            plugin_path: PathBuf::from("plugin.dll"),
            device_index: 0,
        }]
    );
    assert_eq!(config.model_dir, PathBuf::from("model-dir"));
    assert_eq!(config.model_name, "kestrel");
    assert_eq!(config.engine.max_context, 2048);
    assert_eq!(config.engine.max_sequences, 8);
    assert_eq!(config.engine.block_size, 16);
    assert_eq!(config.engine.compute_dtype, None);
    assert_eq!(config.engine.kv_blocks_override, None);
    assert_eq!(
        config.engine.post_load_vram_reserve_bytes,
        512 * 1024 * 1024
    );
    assert_eq!(config.engine.model_options.len(), 1);
    assert_eq!(
        model_option(&config.engine, "vramReserveBytes"),
        Some(&Value::String("536870912".to_string()))
    );
    assert_eq!(config.max_batch, 8);
    assert_eq!(config.schedule_policy, SchedulePolicy::Lpm);
    assert_eq!(config.schedule_conservativeness, 1.0);
    assert_eq!(config.model_package, None);
}

#[test]
fn build_serve_config_maps_model_package() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-package",
        "package-dir",
    ]);
    let config = build_serve_config(&args).expect("valid serve config");
    assert_eq!(config.model_package, Some(PathBuf::from("package-dir")));
    assert_eq!(config.stage_backends.len(), 1);
}

#[test]
fn build_serve_config_maps_single_plugin_device_index() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--device-index",
        "2",
    ]);
    let config = build_serve_config(&args).expect("valid serve config");
    assert_eq!(
        config.stage_backends,
        vec![StageBackend {
            plugin_path: PathBuf::from("plugin.dll"),
            device_index: 2,
        }]
    );
}

#[test]
fn build_serve_config_maps_repeated_stage_plugins() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--stage-plugin",
        "stage-a.dll",
        "--stage-plugin",
        "stage-b.dll@2",
        "--model",
        "model-dir",
    ]);
    let config = build_serve_config(&args).expect("valid stage backends");
    assert_eq!(
        config.stage_backends,
        vec![
            StageBackend {
                plugin_path: PathBuf::from("stage-a.dll"),
                device_index: 0,
            },
            StageBackend {
                plugin_path: PathBuf::from("stage-b.dll"),
                device_index: 2,
            },
        ]
    );
}

#[test]
fn build_serve_config_rejects_invalid_stage_plugin_spec() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--stage-plugin",
        "stage.dll@4294967296",
        "--model",
        "model-dir",
    ]);
    let error = build_serve_config(&args).expect_err("invalid device index must fail");
    assert!(
        error.to_string().contains("invalid device index"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_serve_config_rejects_empty_stage_plugin_spec() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--stage-plugin",
        "",
        "--model",
        "model-dir",
    ]);
    let error = build_serve_config(&args).expect_err("empty stage plugin spec must fail");
    assert!(
        error
            .to_string()
            .contains("stage plugin spec must not be empty"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_serve_config_maps_overrides() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--name",
        "test-model",
        "--max-context",
        "4096",
        "--max-sequences",
        "4",
        "--block-size",
        "32",
        "--compute-dtype",
        "bf16",
        "--kv-blocks",
        "128",
        "--max-batch",
        "16",
        "--vram-reserve-mb",
        "0",
        "--schedule-policy",
        "fcfs",
        "--schedule-conservativeness",
        "2.5",
        "--model-option",
        "prefillChunkTokens=64",
        "--model-option",
        "prefixStateSlots=2",
    ]);
    let config = build_serve_config(&args).expect("valid serve config");
    assert_eq!(config.model_name, "test-model");
    assert_eq!(config.engine.max_context, 4096);
    assert_eq!(config.engine.max_sequences, 4);
    assert_eq!(config.engine.block_size, 32);
    assert_eq!(config.engine.compute_dtype, Some(KESTREL_DTYPE_BF16));
    assert_eq!(config.engine.kv_blocks_override, Some(128));
    assert_eq!(config.engine.post_load_vram_reserve_bytes, 0);
    assert_eq!(config.engine.model_options.len(), 3);
    assert_eq!(
        model_option(&config.engine, "prefillChunkTokens"),
        Some(&Value::String("64".to_string()))
    );
    assert_eq!(
        model_option(&config.engine, "prefixStateSlots"),
        Some(&Value::String("2".to_string()))
    );
    assert_eq!(
        model_option(&config.engine, "vramReserveBytes"),
        Some(&Value::String("0".to_string()))
    );
    assert_eq!(config.max_batch, 16);
    assert_eq!(config.schedule_policy, SchedulePolicy::Fcfs);
    assert_eq!(config.schedule_conservativeness, 2.5);
}

#[test]
fn build_serve_config_rejects_invalid_options_and_vram_overflow() {
    let overflow = u64::MAX.to_string();
    for (flag, value, fragment) in [
        ("--schedule-policy", "bogus", "unsupported schedule policy"),
        ("--schedule-conservativeness", "5", "conservativeness"),
        ("--schedule-conservativeness", "NaN", "conservativeness"),
        ("--vram-reserve-mb", overflow.as_str(), "overflows"),
        ("--model-option", "missing_equals", "KEY=VALUE"),
        ("--model-option", "=value", "key must not be empty"),
    ] {
        let args = serve_args(&[
            "kestrel",
            "serve",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
            flag,
            value,
        ]);
        let error = build_serve_config(&args).expect_err("invalid value must fail");
        assert!(
            error.to_string().contains(fragment),
            "unexpected error for {flag}: {error:#}"
        );
    }
}

#[test]
fn build_serve_config_maps_zero_model_option_and_rejects_duplicate_options() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-option",
        "prefillChunkTokens=0",
    ]);
    let config = build_serve_config(&args).expect("zero model option");
    assert_eq!(
        model_option(&config.engine, "prefillChunkTokens"),
        Some(&Value::String("0".to_string()))
    );

    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-option",
        "dup=1",
        "--model-option",
        "dup=2",
    ]);
    let error = build_serve_config(&args).expect_err("duplicate model option must fail");
    assert!(
        error.to_string().contains("duplicate"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_serve_config_maps_each_compute_dtype() {
    let expected = [
        ("f32", KESTREL_DTYPE_F32),
        ("f16", KESTREL_DTYPE_F16),
        ("bf16", KESTREL_DTYPE_BF16),
    ];
    for (dtype, expected_id) in expected {
        let args = serve_args(&[
            "kestrel",
            "serve",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
            "--compute-dtype",
            dtype,
        ]);
        let config = build_serve_config(&args).expect("valid compute dtype");
        assert_eq!(
            config.engine.compute_dtype,
            Some(expected_id),
            "expected dtype {dtype} to map to {expected_id}"
        );
    }
}

#[test]
fn build_serve_config_rejects_zero_numeric_options() {
    for flag in [
        "--max-context",
        "--max-sequences",
        "--block-size",
        "--kv-blocks",
        "--max-batch",
    ] {
        let argv = [
            "kestrel",
            "serve",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
            flag,
            "0",
        ];
        let args = serve_args(&argv);
        let error = build_serve_config(&args).expect_err("zero value must be rejected");
        assert!(
            error.to_string().contains(flag),
            "expected error for {flag} to mention the flag, got: {error:#}"
        );
    }
}

#[test]
fn build_serve_config_rejects_invalid_compute_dtype() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--compute-dtype",
        "int8",
    ]);
    let error = build_serve_config(&args).expect_err("invalid dtype must be rejected");
    assert!(
        error.to_string().contains("unsupported compute dtype"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn build_serve_config_accepts_model_package_with_model_options() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-package",
        "package-dir",
        "--model-option",
        "disableDflash2=true",
        "--model-option",
        "prefillChunkTokens=128",
    ]);
    let config = build_serve_config(&args).expect("package options are passed through");
    assert_eq!(config.model_package, Some(PathBuf::from("package-dir")));
    assert_eq!(config.stage_backends.len(), 1);
    assert_eq!(
        model_option(&config.engine, "disableDflash2"),
        Some(&Value::String("true".to_string()))
    );
    assert_eq!(
        model_option(&config.engine, "prefillChunkTokens"),
        Some(&Value::String("128".to_string()))
    );
}

#[test]
fn help_documents_generic_model_options_and_vram_reserve() {
    for subcommand in ["generate", "serve"] {
        let error = Cli::try_parse_from(["kestrel", subcommand, "--help"])
            .expect_err("--help produces a clap error");
        let help = error.to_string();
        for expected in [
            "--model-option",
            "KEY=VALUE",
            "--vram-reserve-mb",
            "--model-package",
            "vramReserveBytes",
        ] {
            assert!(
                help.contains(expected),
                "missing help text {expected}: {help}"
            );
        }
        for removed in [
            "--dflash2-model",
            "--no-dflash2",
            "--prefill-chunk-tokens",
            "--prefix-state-slots",
            "--radix-eviction-policy",
            "--hybrid-checkpoints-level",
            "--expert-vram-mb",
            "--expert-store-dir",
            "--kv-tier-ram-mb",
            "--kv-store-dir",
            "--kv-quant",
        ] {
            assert!(
                !help.contains(removed),
                "removed flag {removed} still documented: {help}"
            );
        }
    }
}

#[test]
fn api_key_option_maps_to_config_and_rejects_blank() {
    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
    ]);
    assert_eq!(build_serve_config(&args).expect("config").api_key, None);

    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--api-key",
        "secret",
    ]);
    assert_eq!(
        build_serve_config(&args).expect("config").api_key,
        Some("secret".to_string())
    );

    let args = serve_args(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--api-key",
        "   ",
    ]);
    let error = build_serve_config(&args).expect_err("blank api key must fail");
    assert!(error.to_string().contains("--api-key"));
}
