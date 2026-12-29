#include "kestrel_model_v1.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EXAMPLE_MODEL_CAPABILITIES \
    (KESTREL_MODEL_CAP_TOKENIZER | KESTREL_MODEL_CAP_CHAT | \
     KESTREL_MODEL_CAP_TOOLS | KESTREL_MODEL_CAP_REASONING)

struct KestrelModelPlugin {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint64_t capability_mask;
};

struct KestrelModelEngine {
    KestrelModelPlugin *plugin;
};

struct KestrelModelProtocol {
    KestrelModelPlugin *plugin;
};

struct KestrelModelOutputParser {
    KestrelModelPlugin *plugin;
};

static const char k_model_info_json[] =
    "{\"modelFamily\":\"example\",\"architecture\":\"echo\",\"vocabSize\":256,"
    "\"contextLength\":4096,\"defaults\":{\"temperature\":0.0,\"topP\":1.0,"
    "\"topK\":0},\"stopTokenIds\":[],\"stopStrings\":[],"
    "\"capabilities\":[\"tokenizer\",\"chat\",\"tools\",\"reasoning\"]}";

static const char k_chat_metadata_json[] =
    "{\"stopTokenIds\":[],\"stopStrings\":[]}";

static void copy_string(char *dst, size_t capacity, const char *src) {
    size_t i = 0u;

    while (i + 1u < capacity && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}

static void write_error_text(KestrelModelBuffer *out, const char *message) {
    uint64_t length;
    uint64_t copy;

    if (out == NULL) {
        return;
    }
    length = (uint64_t)strlen(message);
    if (out->data != NULL && out->capacity > 0u) {
        copy = length < out->capacity ? length : out->capacity;
        if (copy > 0u) {
            memcpy(out->data, message, (size_t)copy);
        }
        out->length = copy;
    } else {
        out->length = length;
    }
}

static KestrelStatus write_bytes(KestrelModelBuffer *out, const void *data,
                                uint64_t length) {
    if (out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->data == NULL || out->capacity < length) {
        out->length = length;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    if (length > 0u) {
        memcpy(out->data, data, (size_t)length);
    }
    out->length = length;
    return KESTREL_OK;
}

KESTREL_MODEL_API KestrelStatus kestrel_model_plugin_query_v1(
    uint32_t want_major, uint32_t want_minor, KestrelModelPluginInfo *out) {
    KestrelModelPluginInfo info;
    uint32_t caller_size;
    size_t copy_size;

    if (want_major != KESTREL_MODEL_ABI_MAJOR ||
        want_minor != KESTREL_MODEL_ABI_MINOR) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (out == NULL ||
        out->struct_size < KESTREL_MODEL_PLUGIN_INFO_SIZE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    caller_size = out->struct_size;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(KestrelModelPluginInfo);
    info.abi_major = KESTREL_MODEL_ABI_MAJOR;
    info.abi_minor = KESTREL_MODEL_ABI_MINOR;
    copy_string(info.name, sizeof(info.name), "kestrel-example-model");
    copy_string(info.package_version, sizeof(info.package_version), "1.0.0");
    copy_string(info.model_family, sizeof(info.model_family), "example");
    copy_string(info.architecture, sizeof(info.architecture), "echo");
    info.capability_mask = EXAMPLE_MODEL_CAPABILITIES;
    copy_size = caller_size < (uint32_t)sizeof(info)
                    ? (size_t)caller_size
                    : sizeof(info);
    memcpy(out, &info, copy_size);
    out->struct_size = (uint32_t)sizeof(info);
    return KESTREL_OK;
}

static KestrelStatus example_plugin_release(KestrelModelPlugin *plugin) {
    if (plugin == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    free(plugin);
    return KESTREL_OK;
}

static KestrelStatus example_engine_create(KestrelModelPlugin *plugin,
                                           const KestrelModelCreateArgs *args,
                                           KestrelModelEngine **out) {
    KestrelModelEngine *engine;

    if (plugin == NULL || args == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < KESTREL_MODEL_CREATE_ARGS_SIZE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->flags != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->model_dir == NULL || args->model_dir[0] == '\0') {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->backend_plugin_path == NULL ||
        args->backend_plugin_path[0] == '\0') {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->options_json.length > 0u && args->options_json.data == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    engine = (KestrelModelEngine *)calloc(1u, sizeof(KestrelModelEngine));
    if (engine == NULL) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    engine->plugin = plugin;
    *out = engine;
    return KESTREL_OK;
}

static KestrelStatus example_engine_destroy(KestrelModelEngine *engine) {
    if (engine == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    free(engine);
    return KESTREL_OK;
}

static KestrelStatus example_engine_stats(KestrelModelEngine *engine,
                                         KestrelModelStats *out) {
    KestrelModelStats stats;
    uint32_t caller_size;
    size_t copy_size;

    if (engine == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->struct_size < KESTREL_MODEL_STATS_SIZE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    caller_size = out->struct_size;
    memset(&stats, 0, sizeof(stats));
    stats.struct_size = (uint32_t)sizeof(KestrelModelStats);
    copy_size = caller_size < (uint32_t)sizeof(stats)
                    ? (size_t)caller_size
                    : sizeof(stats);
    memcpy(out, &stats, copy_size);
    out->struct_size = (uint32_t)sizeof(stats);
    return KESTREL_OK;
}

static KestrelStatus example_engine_generate(KestrelModelEngine *engine,
                                            const KestrelModelBatchArgs *args) {
    uint32_t r;

    if (engine == NULL || args == NULL || engine->plugin == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < KESTREL_MODEL_BATCH_ARGS_SIZE) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_requests == 0u) {
        return KESTREL_OK;
    }
    if (args->requests == NULL || args->outputs == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }

    for (r = 0u; r < args->num_requests; ++r) {
        const KestrelModelRequest *request = &args->requests[r];
        KestrelModelOutput *output = &args->outputs[r];

        if (request->struct_size < KESTREL_MODEL_REQUEST_SIZE) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (request->media_count > 0u) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (request->flags != 0u) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!isfinite(request->min_p) || request->min_p < 0.0f ||
            request->min_p > 1.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (output->struct_size < KESTREL_MODEL_OUTPUT_SIZE) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (request->max_new_tokens == 0u) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (request->prompt_len > 0u && request->prompt == NULL) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (request->stop_len > 0u && request->stop_tokens == NULL) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (output->tokens_capacity < request->max_new_tokens) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (output->tokens == NULL) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }

    for (r = 0u; r < args->num_requests; ++r) {
        const KestrelModelRequest *request = &args->requests[r];
        KestrelModelOutput *output = &args->outputs[r];
        uint32_t emitted = 0u;
        uint32_t finish_reason = KESTREL_MODEL_FINISH_LENGTH;
        uint32_t i;

        for (i = 0u; i < request->max_new_tokens; ++i) {
            uint32_t base;
            uint32_t token;
            uint32_t s;
            int is_stop = 0;

            if (request->prompt_len == 0u) {
                base = 1u;
            } else {
                base = request->prompt[i % request->prompt_len];
            }
            token = base + i;
            for (s = 0u; s < request->stop_len; ++s) {
                if (request->stop_tokens[s] == token) {
                    is_stop = 1;
                    break;
                }
            }
            if (is_stop) {
                finish_reason = KESTREL_MODEL_FINISH_STOP_TOKEN;
                break;
            }
            output->tokens[emitted] = token;
            ++emitted;
            if (args->on_token != NULL) {
                args->on_token(args->user_data, r, token);
            }
        }
        output->tokens_len = emitted;
        output->finish_reason = finish_reason;
    }
    return KESTREL_OK;
}

static KestrelStatus example_protocol_create(
    KestrelModelPlugin *plugin, const KestrelModelProtocolCreateArgs *args,
    KestrelModelProtocol **protocol_out) {
    KestrelModelProtocol *protocol;

    if (plugin == NULL || args == NULL || protocol_out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < (uint32_t)sizeof(KestrelModelProtocolCreateArgs) ||
        args->flags != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->model_dir == NULL || args->model_dir[0] == '\0') {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->options_json.length > 0u && args->options_json.data == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    protocol = (KestrelModelProtocol *)calloc(1u, sizeof(KestrelModelProtocol));
    if (protocol == NULL) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    protocol->plugin = plugin;
    *protocol_out = protocol;
    return KESTREL_OK;
}

static KestrelStatus example_protocol_destroy(KestrelModelProtocol *protocol) {
    if (protocol == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    free(protocol);
    return KESTREL_OK;
}

static KestrelStatus example_protocol_model_info(KestrelModelProtocol *protocol,
                                                KestrelModelBuffer *out) {
    if (protocol == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return write_bytes(out, k_model_info_json,
                       (uint64_t)(sizeof(k_model_info_json) - 1u));
}

static KestrelStatus example_protocol_tokenize(
    KestrelModelProtocol *protocol, const KestrelModelTokenizeArgs *args,
    KestrelModelTokenBuffer *out) {
    uint64_t i;

    if (protocol == NULL || args == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < (uint32_t)sizeof(KestrelModelTokenizeArgs) ||
        (args->flags & ~1u) != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->text.length > 0u && args->text.data == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->data == NULL || out->capacity < args->text.length) {
        out->length = args->text.length;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    for (i = 0u; i < args->text.length; ++i) {
        out->data[i] = (uint32_t)args->text.data[i];
    }
    out->length = args->text.length;
    return KESTREL_OK;
}

static KestrelStatus example_protocol_detokenize(
    KestrelModelProtocol *protocol, const KestrelModelDetokenizeArgs *args,
    KestrelModelBuffer *out) {
    uint64_t i;

    if (protocol == NULL || args == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < (uint32_t)sizeof(KestrelModelDetokenizeArgs) ||
        (args->flags & ~1u) != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->tokens.length > 0u && args->tokens.data == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (i = 0u; i < args->tokens.length; ++i) {
        if (args->tokens.data[i] > 255u) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (out->data == NULL || out->capacity < args->tokens.length) {
        out->length = args->tokens.length;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    for (i = 0u; i < args->tokens.length; ++i) {
        out->data[i] = (uint8_t)args->tokens.data[i];
    }
    out->length = args->tokens.length;
    return KESTREL_OK;
}

static KestrelStatus example_protocol_chat_render(
    KestrelModelProtocol *protocol, const KestrelModelChatArgs *args,
    KestrelModelChatOutput *out) {
    uint64_t i;
    uint64_t metadata_len = (uint64_t)(sizeof(k_chat_metadata_json) - 1u);

    if (protocol == NULL || args == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->struct_size < (uint32_t)sizeof(KestrelModelChatOutput)) {
        write_error_text(&out->error_text, "chat output struct_size too small");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < (uint32_t)sizeof(KestrelModelChatArgs) ||
        args->flags != 0u) {
        write_error_text(&out->error_text, "invalid chat render args");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->request_json.length > 0u && args->request_json.data == NULL) {
        write_error_text(&out->error_text, "chat request data is null");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->media_count > 0u) {
        if (args->media == NULL) {
            write_error_text(&out->error_text, "chat media data is null");
            return KESTREL_ERR_INVALID_ARG;
        }
        write_error_text(&out->error_text, "media is not supported");
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (out->tokens.data == NULL ||
        out->tokens.capacity < args->request_json.length ||
        out->metadata_json.data == NULL ||
        out->metadata_json.capacity < metadata_len) {
        out->tokens.length = args->request_json.length;
        out->metadata_json.length = metadata_len;
        return KESTREL_ERR_BUFFER_TOO_SMALL;
    }
    for (i = 0u; i < args->request_json.length; ++i) {
        out->tokens.data[i] = (uint32_t)args->request_json.data[i];
    }
    if (metadata_len > 0u) {
        memcpy(out->metadata_json.data, k_chat_metadata_json,
               (size_t)metadata_len);
    }
    out->tokens.length = args->request_json.length;
    out->metadata_json.length = metadata_len;
    out->flags = 0u;
    out->thinking_budget_max = 0u;
    out->thinking_close_token_id = 0u;
    out->error_text.length = 0u;
    return KESTREL_OK;
}

static KestrelStatus example_protocol_output_parser_create(
    KestrelModelProtocol *protocol, const KestrelModelParserArgs *args,
    KestrelModelOutputParser **parser_out, KestrelModelBuffer *error_text) {
    KestrelModelOutputParser *parser;

    if (protocol == NULL || args == NULL || parser_out == NULL) {
        write_error_text(error_text, "invalid parser create arguments");
        return KESTREL_ERR_INVALID_ARG;
    }
    *parser_out = NULL;
    if (args->struct_size < (uint32_t)sizeof(KestrelModelParserArgs)) {
        write_error_text(error_text, "parser args struct_size too small");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->flags != 0u) {
        write_error_text(error_text, "parser args flags must be zero");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->options_json.length > 0u && args->options_json.data == NULL) {
        write_error_text(error_text, "parser options data is null");
        return KESTREL_ERR_INVALID_ARG;
    }
    parser = (KestrelModelOutputParser *)calloc(1u,
                                               sizeof(KestrelModelOutputParser));
    if (parser == NULL) {
        write_error_text(error_text, "out of memory");
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    parser->plugin = protocol->plugin;
    *parser_out = parser;
    if (error_text != NULL) {
        error_text->length = 0u;
    }
    return KESTREL_OK;
}

static KestrelStatus example_output_parser_destroy(
    KestrelModelOutputParser *parser) {
    if (parser == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    free(parser);
    return KESTREL_OK;
}

static uint64_t json_escape_byte(uint8_t byte, char *out) {
    static const char hex[] = "0123456789abcdef";

    switch (byte) {
        case '"':
            out[0] = '\\';
            out[1] = '"';
            return 2u;
        case '\\':
            out[0] = '\\';
            out[1] = '\\';
            return 2u;
        case '\n':
            out[0] = '\\';
            out[1] = 'n';
            return 2u;
        case '\r':
            out[0] = '\\';
            out[1] = 'r';
            return 2u;
        case '\t':
            out[0] = '\\';
            out[1] = 't';
            return 2u;
        case '\b':
            out[0] = '\\';
            out[1] = 'b';
            return 2u;
        case '\f':
            out[0] = '\\';
            out[1] = 'f';
            return 2u;
        default:
            if (byte < 0x20u) {
                out[0] = '\\';
                out[1] = 'u';
                out[2] = '0';
                out[3] = '0';
                out[4] = hex[(byte >> 4) & 0x0fu];
                out[5] = hex[byte & 0x0fu];
                return 6u;
            }
            out[0] = (char)byte;
            return 1u;
    }
}

static KestrelStatus example_output_parser_push(
    KestrelModelOutputParser *parser, const KestrelModelParserPushArgs *args,
    KestrelModelParserOutput *out) {
    static const char prefix[] = "[{\"type\":\"content\",\"text\":\"";
    static const char suffix[] = "\"}]";
    static const char empty_events[] = "[]";
    uint64_t i;
    uint64_t escaped_len = 0u;
    uint64_t total_len;
    size_t pos = 0u;
    char *events;
    KestrelStatus status;

    if (parser == NULL || args == NULL || out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->struct_size < (uint32_t)sizeof(KestrelModelParserOutput)) {
        write_error_text(&out->error_text,
                         "parser output struct_size too small");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < (uint32_t)sizeof(KestrelModelParserPushArgs)) {
        write_error_text(&out->error_text,
                         "parser push args struct_size too small");
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((args->flags & ~1u) != 0u) {
        write_error_text(&out->error_text, "parser push flags invalid");
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->tokens.length > 0u && args->tokens.data == NULL) {
        write_error_text(&out->error_text, "parser tokens data is null");
        return KESTREL_ERR_INVALID_ARG;
    }
    out->flags = 0u;
    out->error_text.length = 0u;
    if (args->tokens.length == 0u) {
        return write_bytes(&out->events_json, empty_events, 2u);
    }
    for (i = 0u; i < args->tokens.length; ++i) {
        char scratch[6];
        uint8_t byte = (uint8_t)(args->tokens.data[i] & 0xffu);
        escaped_len += json_escape_byte(byte, scratch);
    }
    total_len = (uint64_t)(sizeof(prefix) - 1u) + escaped_len +
                (uint64_t)(sizeof(suffix) - 1u);
    events = (char *)malloc((size_t)total_len);
    if (events == NULL) {
        write_error_text(&out->error_text, "out of memory");
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    memcpy(events + pos, prefix, sizeof(prefix) - 1u);
    pos += sizeof(prefix) - 1u;
    for (i = 0u; i < args->tokens.length; ++i) {
        char scratch[6];
        uint8_t byte = (uint8_t)(args->tokens.data[i] & 0xffu);
        uint64_t n = json_escape_byte(byte, scratch);
        memcpy(events + pos, scratch, (size_t)n);
        pos += (size_t)n;
    }
    memcpy(events + pos, suffix, sizeof(suffix) - 1u);
    pos += sizeof(suffix) - 1u;
    status = write_bytes(&out->events_json, events, (uint64_t)pos);
    free(events);
    return status;
}

static KestrelStatus example_engine_generate_round(
    KestrelModelEngine *engine, const KestrelModelRoundBatchArgs *round_args) {
    KestrelModelBatchArgs args;

    if (engine == NULL || round_args == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (round_args->struct_size < KESTREL_MODEL_ROUND_ARGS_SIZE ||
        round_args->flags != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (round_args->num_requests == 0u) {
        return KESTREL_OK;
    }
    memset(&args, 0, sizeof(args));
    args.struct_size = (uint32_t)sizeof(args);
    args.num_requests = round_args->num_requests;
    args.requests = round_args->requests;
    args.outputs = round_args->outputs;
    args.on_token = round_args->on_token;
    args.user_data = round_args->user_data;
    args.session_ids = round_args->session_ids;
    args.thinking_budget_max = round_args->thinking_budget_max;
    args.thinking_close_tokens = round_args->thinking_close_tokens;
    return example_engine_generate(engine, &args);
}

static const KestrelModelApi k_model_api = {
    (uint32_t)sizeof(KestrelModelApi),
    KESTREL_MODEL_ABI_MAJOR,
    KESTREL_MODEL_ABI_MINOR,
    0u,
    example_plugin_release,
    example_engine_create,
    example_engine_destroy,
    example_engine_generate,
    example_engine_stats,
    example_protocol_create,
    example_protocol_destroy,
    example_protocol_model_info,
    example_protocol_tokenize,
    example_protocol_detokenize,
    example_protocol_chat_render,
    example_protocol_output_parser_create,
    example_output_parser_destroy,
    example_output_parser_push,
    example_engine_generate_round,
};

KESTREL_MODEL_API KestrelStatus kestrel_model_plugin_open_v1(
    uint32_t abi_major, uint32_t abi_minor, KestrelModelPlugin **plugin_out,
    const KestrelModelApi **api_out) {
    KestrelModelPlugin *plugin;

    if (abi_major != KESTREL_MODEL_ABI_MAJOR ||
        abi_minor != KESTREL_MODEL_ABI_MINOR) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (plugin_out == NULL || api_out == NULL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    plugin = (KestrelModelPlugin *)calloc(1u, sizeof(KestrelModelPlugin));
    if (plugin == NULL) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    plugin->abi_major = abi_major;
    plugin->abi_minor = abi_minor;
    plugin->capability_mask = EXAMPLE_MODEL_CAPABILITIES;
    *plugin_out = plugin;
    *api_out = &k_model_api;
    return KESTREL_OK;
}