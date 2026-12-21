use super::*;

fn parse(args: &[&str]) -> Cli {
    Cli::try_parse_from(args).expect("parse CLI arguments")
}

#[test]
fn parses_conformance_args_with_default_json() {
    let cli = parse(&["kestrel", "conformance", "--plugin", "plugin.dll"]);
    match cli.command {
        Commands::Conformance(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert!(!args.json);
        }
        Commands::Doctor(_) | Commands::Generate(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected conformance command")
        }
    }
}

#[test]
fn parses_conformance_args_with_json() {
    let cli = parse(&["kestrel", "conformance", "--plugin", "plugin.dll", "--json"]);
    match cli.command {
        Commands::Conformance(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert!(args.json);
        }
        Commands::Doctor(_) | Commands::Generate(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected conformance command")
        }
    }
}

#[test]
fn parses_generate_args_with_defaults() {
    let cli = parse(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1,2,3",
    ]);
    match cli.command {
        Commands::Generate(args) => {
            assert_eq!(args.plugin, Some(PathBuf::from("plugin.dll")));
            assert!(args.stage_plugin.is_empty());
            assert_eq!(args.model, PathBuf::from("model-dir"));
            assert_eq!(args.model_package, None);
            assert_eq!(args.prompt_ids.as_deref(), Some("1,2,3"));
            assert_eq!(args.prompt, None);
            assert!(args.stop_tokens.is_empty());
            assert!(!args.stream);
            assert_eq!(args.max_new_tokens, None);
            assert_eq!(args.temperature, 0.0);
            assert_eq!(args.top_p, 1.0);
            assert_eq!(args.top_k, 0);
            assert_eq!(args.min_p, 0.0);
            assert_eq!(args.seed, 0);
            assert_eq!(args.max_context, None);
            assert_eq!(args.max_sequences, 1);
            assert_eq!(args.block_size, 16);
            assert_eq!(args.compute_dtype, None);
            assert_eq!(args.kv_blocks, None);
            assert_eq!(args.vram_reserve_mb, None);
            assert!(args.model_options.is_empty());
        }
        Commands::Conformance(_) | Commands::Doctor(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected generate command")
        }
    }
}

#[test]
fn parses_generate_and_serve_model_package_flags() {
    let cli = parse(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-package",
        "package-dir",
        "--prompt-ids",
        "1",
    ]);
    match cli.command {
        Commands::Generate(args) => {
            assert_eq!(args.model_package, Some(PathBuf::from("package-dir")));
        }
        _ => panic!("expected generate command"),
    }
    let cli = parse(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--model-package",
        "package.json",
    ]);
    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.model_package, Some(PathBuf::from("package.json")));
        }
        _ => panic!("expected serve command"),
    }
}

#[test]
fn parses_generate_args_with_overrides() {
    let cli = parse(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "4,5",
        "--stop-token",
        "2",
        "--stop-token",
        "42",
        "--stream",
        "--max-new-tokens",
        "4",
        "--temperature",
        "0.7",
        "--top-p",
        "0.9",
        "--top-k",
        "40",
        "--min-p",
        "0.05",
        "--seed",
        "42",
        "--max-context",
        "512",
        "--max-sequences",
        "2",
        "--block-size",
        "8",
        "--compute-dtype",
        "bf16",
        "--kv-blocks",
        "64",
        "--vram-reserve-mb",
        "256",
        "--model-option",
        "prefillChunkTokens=128",
        "--model-option",
        "disableDflash2=true",
    ]);
    match cli.command {
        Commands::Generate(args) => {
            assert_eq!(args.prompt_ids.as_deref(), Some("4,5"));
            assert_eq!(args.prompt, None);
            assert_eq!(args.stop_tokens, vec![2, 42]);
            assert_eq!(args.max_new_tokens, Some(4));
            assert!(args.stream);
            assert_eq!(args.temperature, 0.7);
            assert_eq!(args.top_p, 0.9);
            assert_eq!(args.top_k, 40);
            assert_eq!(args.min_p, 0.05);
            assert_eq!(args.seed, 42);
            assert_eq!(args.max_context, Some(512));
            assert_eq!(args.max_sequences, 2);
            assert_eq!(args.block_size, 8);
            assert_eq!(args.compute_dtype.as_deref(), Some("bf16"));
            assert_eq!(args.kv_blocks, Some(64));
            assert_eq!(args.vram_reserve_mb, Some(256));
            assert_eq!(
                args.model_options,
                vec![
                    "prefillChunkTokens=128".to_string(),
                    "disableDflash2=true".to_string()
                ]
            );
        }
        Commands::Conformance(_) | Commands::Doctor(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected generate command")
        }
    }
}

#[test]
fn rejects_generate_args_with_invalid_stop_token() {
    for raw in ["abc", "-1", "4294967296", "1.5", ""] {
        let result = Cli::try_parse_from([
            "kestrel",
            "generate",
            "--plugin",
            "plugin.dll",
            "--model",
            "model-dir",
            "--prompt-ids",
            "1",
            "--stop-token",
            raw,
        ]);
        assert!(
            result.is_err(),
            "expected stop token {raw:?} to be rejected"
        );
    }
}

#[test]
fn parses_generate_args_with_repeated_stop_tokens_preserving_order() {
    let cli = parse(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt",
        "hello",
        "--stop-token",
        "5",
        "--stop-token",
        "2",
        "--stop-token",
        "5",
    ]);
    match cli.command {
        Commands::Generate(args) => {
            assert_eq!(args.stop_tokens, vec![5, 2, 5]);
            assert!(!args.stream);
        }
        _ => panic!("expected generate command"),
    }
}

#[test]
fn parses_serve_args_with_defaults() {
    let cli = parse(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
    ]);
    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.plugin, Some(PathBuf::from("plugin.dll")));
            assert!(args.stage_plugin.is_empty());
            assert_eq!(args.model, PathBuf::from("model-dir"));
            assert_eq!(args.model_package, None);
            assert_eq!(args.name, "kestrel");
            assert_eq!(args.host, "127.0.0.1");
            assert_eq!(args.port, 18000);
            assert_eq!(args.max_context, None);
            assert_eq!(args.max_sequences, 8);
            assert_eq!(args.block_size, 16);
            assert_eq!(args.compute_dtype, None);
            assert_eq!(args.kv_blocks, None);
            assert_eq!(args.vram_reserve_mb, None);
            assert_eq!(args.max_batch, 8);
            assert_eq!(args.schedule_policy, "lpm");
            assert_eq!(args.schedule_conservativeness, 1.0);
            assert!(args.model_options.is_empty());
        }
        Commands::Conformance(_)
        | Commands::Doctor(_)
        | Commands::Generate(_)
        | Commands::Plan(_) => {
            panic!("expected serve command")
        }
    }
}

#[test]
fn parses_serve_args_with_overrides() {
    let cli = parse(&[
        "kestrel",
        "serve",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--name",
        "test-model",
        "--host",
        "0.0.0.0",
        "--port",
        "18080",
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
        "128",
        "--schedule-policy",
        "fcfs",
        "--schedule-conservativeness",
        "2.5",
        "--model-option",
        "prefillChunkTokens=64",
        "--model-option",
        "prefixStateSlots=6",
    ]);
    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.name, "test-model");
            assert_eq!(args.host, "0.0.0.0");
            assert_eq!(args.port, 18080);
            assert_eq!(args.max_context, Some(4096));
            assert_eq!(args.max_sequences, 4);
            assert_eq!(args.block_size, 32);
            assert_eq!(args.compute_dtype.as_deref(), Some("bf16"));
            assert_eq!(args.kv_blocks, Some(128));
            assert_eq!(args.vram_reserve_mb, Some(128));
            assert_eq!(args.max_batch, 16);
            assert_eq!(args.schedule_policy, "fcfs");
            assert_eq!(args.schedule_conservativeness, 2.5);
            assert_eq!(
                args.model_options,
                vec![
                    "prefillChunkTokens=64".to_string(),
                    "prefixStateSlots=6".to_string()
                ]
            );
        }
        Commands::Conformance(_)
        | Commands::Doctor(_)
        | Commands::Generate(_)
        | Commands::Plan(_) => {
            panic!("expected serve command")
        }
    }
}

#[test]
fn rejects_serve_without_plugin_or_model() {
    let missing_plugin = Cli::try_parse_from(["kestrel", "serve", "--model", "model-dir"]);
    assert!(missing_plugin.is_err());
    let missing_model = Cli::try_parse_from(["kestrel", "serve", "--plugin", "plugin.dll"]);
    assert!(missing_model.is_err());
}

#[test]
fn parses_generate_args_with_prompt_text() {
    let cli = parse(&[
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt",
        "hello world",
    ]);
    match cli.command {
        Commands::Generate(args) => {
            assert_eq!(args.plugin, Some(PathBuf::from("plugin.dll")));
            assert_eq!(args.model, PathBuf::from("model-dir"));
            assert_eq!(args.prompt.as_deref(), Some("hello world"));
            assert_eq!(args.prompt_ids, None);
        }
        Commands::Conformance(_) | Commands::Doctor(_) | Commands::Plan(_) | Commands::Serve(_) => {
            panic!("expected generate command")
        }
    }
}

#[test]
fn rejects_generate_with_both_prompt_and_prompt_ids() {
    let error = Cli::try_parse_from([
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1,2",
        "--prompt",
        "hello",
    ])
    .expect_err("conflicting prompt sources must be rejected");
    let message = error.to_string();
    assert!(
        message.contains("--prompt") && message.contains("--prompt-ids"),
        "unexpected error: {message}"
    );
}

#[test]
fn rejects_generate_without_prompt_or_prompt_ids() {
    let error = Cli::try_parse_from([
        "kestrel",
        "generate",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
    ])
    .expect_err("missing prompt source must be rejected");
    let message = error.to_string();
    assert!(
        message.contains("--prompt-ids"),
        "unexpected error: {message}"
    );
}

#[test]
fn parses_prompt_ids() {
    assert_eq!(parse_prompt_ids("1,2,3").expect("valid ids"), vec![1, 2, 3]);
    assert_eq!(parse_prompt_ids(" 7 , 0 ").expect("valid ids"), vec![7, 0]);
    assert_eq!(parse_prompt_ids("42").expect("valid id"), vec![42]);
}

#[test]
fn rejects_invalid_prompt_ids() {
    for raw in ["", "   ", "1,,2", ",1", "1,", "1,x", "-1", "4294967296"] {
        assert!(
            parse_prompt_ids(raw).is_err(),
            "expected prompt ids {raw:?} to be rejected"
        );
    }
}

#[test]
fn parses_doctor_args_with_default_json() {
    let cli = parse(&["kestrel", "doctor", "--plugin", "plugin.dll"]);
    match cli.command {
        Commands::Doctor(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert!(!args.json);
        }
        _ => panic!("expected doctor command"),
    }
}

#[test]
fn parses_doctor_args_with_json() {
    let cli = parse(&["kestrel", "doctor", "--plugin", "plugin.dll", "--json"]);
    match cli.command {
        Commands::Doctor(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert!(args.json);
        }
        _ => panic!("expected doctor command"),
    }
}

#[test]
fn rejects_doctor_without_plugin() {
    assert!(Cli::try_parse_from(["kestrel", "doctor"]).is_err());
}

#[test]
fn parses_plan_args_with_defaults() {
    let cli = parse(&[
        "kestrel",
        "plan",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
    ]);
    match cli.command {
        Commands::Plan(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert_eq!(args.model, PathBuf::from("model-dir"));
            assert_eq!(args.stages, 1);
            assert_eq!(args.device_index, 0);
            assert_eq!(args.max_context, 2048);
            assert_eq!(args.max_sequences, 8);
            assert_eq!(args.block_size, 16);
            assert_eq!(args.compute_dtype, None);
            assert_eq!(args.kv_blocks, None);
            assert!(!args.json);
        }
        _ => panic!("expected plan command"),
    }
}

#[test]
fn parses_plan_args_with_overrides() {
    let cli = parse(&[
        "kestrel",
        "plan",
        "--plugin",
        "plugin.dll",
        "--model",
        "model-dir",
        "--stages",
        "2",
        "--device-index",
        "3",
        "--max-context",
        "4096",
        "--max-sequences",
        "4",
        "--block-size",
        "32",
        "--compute-dtype",
        "f16",
        "--kv-blocks",
        "64",
        "--json",
    ]);
    match cli.command {
        Commands::Plan(args) => {
            assert_eq!(args.plugin, PathBuf::from("plugin.dll"));
            assert_eq!(args.model, PathBuf::from("model-dir"));
            assert_eq!(args.stages, 2);
            assert_eq!(args.device_index, 3);
            assert_eq!(args.max_context, 4096);
            assert_eq!(args.max_sequences, 4);
            assert_eq!(args.block_size, 32);
            assert_eq!(args.compute_dtype.as_deref(), Some("f16"));
            assert_eq!(args.kv_blocks, Some(64));
            assert!(args.json);
        }
        _ => panic!("expected plan command"),
    }
}

#[test]
fn rejects_plan_without_plugin_or_model() {
    assert!(Cli::try_parse_from(["kestrel", "plan", "--model", "model-dir"]).is_err());
    assert!(Cli::try_parse_from(["kestrel", "plan", "--plugin", "plugin.dll"]).is_err());
}

#[test]
fn parses_compute_dtype() {
    assert_eq!(parse_dtype("f32").expect("f32"), KESTREL_DTYPE_F32);
    assert_eq!(parse_dtype("f16").expect("f16"), KESTREL_DTYPE_F16);
    assert_eq!(parse_dtype("bf16").expect("bf16"), KESTREL_DTYPE_BF16);
}

#[test]
fn parses_schedule_policy_aliases_and_rejects_unknown_policy() {
    assert_eq!(
        parse_schedule_policy("lpm").expect("lpm policy"),
        kestrel_serve::SchedulePolicy::Lpm
    );
    assert_eq!(
        parse_schedule_policy("longest_prefix_match").expect("LPM alias"),
        kestrel_serve::SchedulePolicy::Lpm
    );
    assert_eq!(
        parse_schedule_policy("FCFS").expect("FCFS policy"),
        kestrel_serve::SchedulePolicy::Fcfs
    );
    assert_eq!(
        parse_schedule_policy("fifo").expect("FIFO alias"),
        kestrel_serve::SchedulePolicy::Fcfs
    );
    let error = parse_schedule_policy("bogus").expect_err("unknown policy must fail");
    assert!(
        error.to_string().contains("unsupported schedule policy"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_unsupported_compute_dtype() {
    for raw in ["", "fp16", "int8", "f8", "bf16 "] {
        assert!(
            parse_dtype(raw).is_err(),
            "expected compute dtype {raw:?} to be rejected"
        );
    }
}

#[test]
fn parses_stage_plugins_for_serve_and_generate() {
    let serve = parse(&[
        "kestrel",
        "serve",
        "--stage-plugin",
        "stage-a.dll",
        "--stage-plugin",
        "stage-b.dll@2",
        "--model",
        "model-dir",
    ]);
    match serve.command {
        Commands::Serve(args) => {
            assert_eq!(args.plugin, None);
            assert_eq!(
                args.stage_plugin,
                vec!["stage-a.dll".to_string(), "stage-b.dll@2".to_string()]
            );
        }
        _ => panic!("expected serve command"),
    }

    let generate = parse(&[
        "kestrel",
        "generate",
        "--stage-plugin",
        "stage-a.dll@1",
        "--stage-plugin",
        "stage-b.dll",
        "--model",
        "model-dir",
        "--prompt-ids",
        "1,2",
    ]);
    match generate.command {
        Commands::Generate(args) => {
            assert_eq!(args.plugin, None);
            assert_eq!(
                args.stage_plugin,
                vec!["stage-a.dll@1".to_string(), "stage-b.dll".to_string()]
            );
        }
        _ => panic!("expected generate command"),
    }
}

#[test]
fn rejects_plugin_and_stage_plugin_together() {
    for argv in [
        vec![
            "kestrel",
            "serve",
            "--plugin",
            "plugin.dll",
            "--stage-plugin",
            "stage.dll",
            "--model",
            "model-dir",
        ],
        vec![
            "kestrel",
            "generate",
            "--plugin",
            "plugin.dll",
            "--stage-plugin",
            "stage.dll",
            "--model",
            "model-dir",
            "--prompt-ids",
            "1",
        ],
    ] {
        let error = Cli::try_parse_from(&argv).expect_err("conflicting plugin flags must fail");
        let message = error.to_string();
        assert!(
            message.contains("--plugin") && message.contains("--stage-plugin"),
            "unexpected error: {message}"
        );
    }
}

#[test]
fn rejects_missing_plugin_and_stage_plugin() {
    for argv in [
        vec!["kestrel", "serve", "--model", "model-dir"],
        vec![
            "kestrel",
            "generate",
            "--model",
            "model-dir",
            "--prompt-ids",
            "1",
        ],
    ] {
        assert!(
            Cli::try_parse_from(&argv).is_err(),
            "missing plugin selection must fail for {argv:?}"
        );
    }
}

#[test]
fn parse_model_options_parses_key_value_pairs_as_strings() {
    assert!(parse_model_options(&[]).expect("empty").is_empty());
    let options = parse_model_options(&[
        "prefillChunkTokens=128".to_string(),
        "dflash2ModelDir=/tmp/draft=1".to_string(),
        "emptyValue=".to_string(),
    ])
    .expect("valid options");
    assert_eq!(
        options.get("prefillChunkTokens"),
        Some(&Value::String("128".to_string()))
    );
    assert_eq!(
        options.get("dflash2ModelDir"),
        Some(&Value::String("/tmp/draft=1".to_string()))
    );
    assert_eq!(
        options.get("emptyValue"),
        Some(&Value::String(String::new()))
    );
}

#[test]
fn parse_model_options_rejects_missing_equals_empty_key_and_duplicates() {
    let no_equals = parse_model_options(&["flag".to_string()]).expect_err("missing equals");
    assert!(
        no_equals.to_string().contains("KEY=VALUE"),
        "unexpected error: {no_equals:#}"
    );
    for raw in ["=value", " =value", "   =value"] {
        let empty_key = parse_model_options(&[raw.to_string()]).expect_err("empty key");
        assert!(
            empty_key.to_string().contains("key must not be empty"),
            "unexpected error for {raw:?}: {empty_key:#}"
        );
    }
    let duplicate = parse_model_options(&["kvQuant=w4".to_string(), "kvQuant=fp8".to_string()])
        .expect_err("duplicate key");
    assert!(
        duplicate.to_string().contains("duplicate") && duplicate.to_string().contains("kvQuant"),
        "unexpected error: {duplicate:#}"
    );
}

#[test]
fn build_model_options_inserts_vram_reserve_bytes_and_checks_overflow() {
    let options = build_model_options(&["prefillChunkTokens=128".to_string()], Some(512))
        .expect("model options");
    assert_eq!(
        options.get("vramReserveBytes"),
        Some(&Value::String((512u64 * 1024 * 1024).to_string()))
    );
    let zero = build_model_options(&[], Some(0)).expect("zero reserve");
    assert_eq!(
        zero.get("vramReserveBytes"),
        Some(&Value::String("0".to_string()))
    );
    let error = build_model_options(&[], Some(u64::MAX)).expect_err("overflow");
    assert!(
        error.to_string().contains("overflows"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn rejects_removed_model_specific_flags_for_generate_and_serve() {
    let removed = [
        vec!["--dflash2-model", "draft"],
        vec!["--no-dflash2"],
        vec!["--prefill-chunk-tokens", "128"],
        vec!["--prefix-state-slots", "2"],
        vec!["--radix-eviction-policy", "lru"],
        vec!["--hybrid-checkpoints-level", "minimal"],
        vec!["--expert-vram-mb", "512"],
        vec!["--expert-store-dir", "experts"],
        vec!["--kv-tier-ram-mb", "64"],
        vec!["--kv-store-dir", "kv-store"],
        vec!["--kv-quant", "w4"],
    ];
    for flag in &removed {
        for base in [
            vec![
                "kestrel",
                "generate",
                "--plugin",
                "plugin.dll",
                "--model",
                "model-dir",
                "--prompt-ids",
                "1",
            ],
            vec![
                "kestrel",
                "serve",
                "--plugin",
                "plugin.dll",
                "--model",
                "model-dir",
            ],
        ] {
            let mut argv = base.clone();
            argv.extend(flag.iter().copied());
            let error = Cli::try_parse_from(&argv)
                .expect_err("removed model-specific flag must be rejected");
            let message = error.to_string();
            assert!(
                message.contains(flag[0]),
                "unexpected error for {:?}: {message}",
                flag[0]
            );
        }
    }
}
