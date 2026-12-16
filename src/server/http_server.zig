//! OpenAI-compatible HTTP server (educational).
//!
//! Serves /health, /v1/models, /v1/chat/completions and /v1/completions over
//! HTTP/1.1 using Zig 0.15's `std.http.Server`. Request handling is written
//! against `std.http.Server.Request`, so it can be driven over a TCP
//! connection or, in tests, over in-memory readers and writers.
//!
//! Text generation is not wired to a model yet: every generate* function
//! returns a fixed demo response, and the CLI says so on startup.

const std = @import("std");
const http = std.http;
const json = std.json;
const Allocator = std.mem.Allocator;

// Import our inference and model components
const models = @import("../models/llama.zig");
const inference = @import("../inference/generation.zig");
const advanced_sampling = @import("../inference/advanced_sampling.zig");
const grammar_constraints = @import("../inference/grammar_constraints.zig");
const chat_templates = @import("../models/chat_templates.zig");

/// HTTP server configuration
pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080, // 0 picks a free port
    api_key: ?[]const u8 = null, // Optional API key authentication
    max_concurrent_requests: u32 = 10, // Advisory: connections are served one at a time
    request_timeout_ms: u32 = 30_000, // Advisory: not enforced yet
    enable_cors: bool = true,
    log_requests: bool = true,
    max_tokens: u32 = 2048, // Default max tokens per request
    enable_streaming: bool = true, // Enable streaming responses
    max_body_bytes: usize = 1024 * 1024,
};

/// OpenAI-compatible request structures
pub const ChatCompletionRequest = struct {
    model: []const u8,
    messages: []const ChatMessage,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    frequency_penalty: ?f32 = null,
    presence_penalty: ?f32 = null,
    stop: ?[]const []const u8 = null,
    stream: ?bool = null,
    // ZigLlama extensions
    sampling_strategy: ?[]const u8 = null, // "mirostat", "typical", etc.
    grammar: ?[]const u8 = null, // JSON schema or regex pattern
    mirostat_tau: ?f32 = null,
    typical_mass: ?f32 = null,
};

pub const ChatMessage = struct {
    role: []const u8, // "system", "user", "assistant"
    content: []const u8,
    name: ?[]const u8 = null,
};

pub const CompletionRequest = struct {
    model: []const u8,
    prompt: []const u8,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    stop: ?[]const []const u8 = null,
    stream: ?bool = null,
    // llama.cpp-style sampling extensions
    typical_p: ?f32 = null,
    mirostat: ?u32 = null, // 0 = off, 1 = Mirostat v1, 2 = Mirostat v2
    mirostat_tau: ?f32 = null,
    mirostat_eta: ?f32 = null,
    repetition_penalty: ?f32 = null,
    // ZigLlama extensions
    sampling_strategy: ?[]const u8 = null,
    grammar: ?[]const u8 = null,
    grammar_type: ?[]const u8 = null, // "json_schema", "regex", ...
};

/// OpenAI-compatible response structures
pub const ChatCompletionResponse = struct {
    id: []const u8,
    object: []const u8 = "chat.completion",
    created: u64,
    model: []const u8,
    choices: []const ChatChoice,
    usage: TokenUsage,
};

pub const ChatChoice = struct {
    index: u32,
    message: ChatMessage,
    finish_reason: ?[]const u8 = null, // "stop", "length", "content_filter"
};

pub const CompletionResponse = struct {
    id: []const u8,
    object: []const u8 = "text_completion",
    created: u64,
    model: []const u8,
    choices: []const CompletionChoice,
    usage: TokenUsage,
};

pub const CompletionChoice = struct {
    text: []const u8,
    index: u32,
    finish_reason: ?[]const u8 = null,
};

pub const TokenUsage = struct {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
};

pub const StreamChunk = struct {
    id: []const u8,
    object: []const u8 = "chat.completion.chunk",
    created: u64,
    model: []const u8,
    choices: []const StreamChoice,
};

pub const StreamChoice = struct {
    index: u32,
    delta: ChatMessage,
    finish_reason: ?[]const u8 = null,
};

/// Model information for /v1/models endpoint
pub const ModelInfo = struct {
    id: []const u8,
    object: []const u8 = "model",
    created: u64,
    owned_by: []const u8,
    permission: []const ModelPermission = &.{},
};

/// Response body of GET /v1/models
pub const ModelListResponse = struct {
    object: []const u8 = "list",
    data: []const ModelInfo,
};

pub const ModelPermission = struct {
    id: []const u8,
    object: []const u8 = "model_permission",
    created: u64,
    allow_create_engine: bool = false,
    allow_sampling: bool = true,
    allow_logprobs: bool = true,
    allow_search_indices: bool = false,
    allow_view: bool = true,
    allow_fine_tuning: bool = false,
    organization: []const u8 = "*",
    group: ?[]const u8 = null,
    is_blocking: bool = false,
};

/// HTTP server with OpenAI-compatible API
pub const ZigLlamaServer = struct {
    allocator: Allocator,
    config: ServerConfig,
    listener: ?std.net.Server,
    model: ?*models.LLaMAModel,
    tokenizer: ?*anyopaque, // Generic tokenizer interface
    request_counter: std.atomic.Value(u64),
    template_manager: chat_templates.ChatTemplateManager,
    default_template: chat_templates.TemplateType,

    const Self = @This();
    const Request = http.Server.Request;

    pub fn init(allocator: Allocator, config: ServerConfig) !Self {
        var template_manager = chat_templates.ChatTemplateManager.init(allocator);
        errdefer template_manager.deinit();

        // Pre-load common templates
        try template_manager.loadTemplate(.Llama2);
        try template_manager.loadTemplate(.Llama3);
        try template_manager.loadTemplate(.ChatML);
        try template_manager.loadTemplate(.Mistral);

        return Self{
            .allocator = allocator,
            .config = config,
            .listener = null,
            .model = null,
            .tokenizer = null,
            .request_counter = std.atomic.Value(u64).init(0),
            .template_manager = template_manager,
            .default_template = .ChatML, // Default to ChatML for broad compatibility
        };
    }

    pub fn deinit(self: *Self) void {
        self.template_manager.deinit();
        if (self.listener) |*l| l.deinit();
        self.listener = null;
    }

    /// Load model for inference
    pub fn loadModel(self: *Self, model: *models.LLaMAModel, tokenizer: *anyopaque, model_name: ?[]const u8) !void {
        self.model = model;
        self.tokenizer = tokenizer;

        // Auto-detect appropriate chat template based on model name
        if (model_name) |name| {
            const detected_template = chat_templates.ChatTemplateManager.detectTemplate(name);
            self.default_template = detected_template;

            // Load the detected template if not already loaded
            self.template_manager.loadTemplate(detected_template) catch |err| {
                std.log.warn("Failed to load template {s}: {t}", .{ detected_template.toString(), err });
            };

            std.log.info("Auto-detected chat template: {s} for model: {s}", .{ detected_template.toString(), name });
        }
    }

    /// Bind the listening socket. Returns the bound port (useful with port 0).
    pub fn listen(self: *Self) !u16 {
        const address = try std.net.Address.resolveIp(self.config.host, self.config.port);
        self.listener = try address.listen(.{ .reuse_address = true });
        return self.listener.?.listen_address.getPort();
    }

    /// Start the HTTP server and serve connections forever, one at a time.
    pub fn start(self: *Self) !void {
        const port = try self.listen();

        std.log.info("🚀 ZigLlama HTTP server listening on {s}:{d}", .{ self.config.host, port });
        std.log.info("📡 OpenAI-compatible API endpoints:", .{});
        std.log.info("   GET  /v1/models", .{});
        std.log.info("   POST /v1/chat/completions", .{});
        std.log.info("   POST /v1/completions", .{});
        std.log.info("   GET  /health", .{});

        while (true) {
            try self.acceptOne();
        }
    }

    /// Accept one connection and serve requests on it until the client
    /// closes it (HTTP/1.1 keep-alive).
    pub fn acceptOne(self: *Self) !void {
        const connection = try self.listener.?.accept();
        defer connection.stream.close();

        var recv_buffer: [8192]u8 = undefined;
        var send_buffer: [8192]u8 = undefined;
        var conn_reader = connection.stream.reader(&recv_buffer);
        var conn_writer = connection.stream.writer(&send_buffer);
        self.serveStream(conn_reader.interface(), &conn_writer.interface);
    }

    /// Serve HTTP requests read from `in`, writing responses to `out`, until
    /// the stream ends or the client asks to close the connection.
    pub fn serveStream(self: *Self, in: *std.Io.Reader, out: *std.Io.Writer) void {
        var server = http.Server.init(in, out);
        while (server.reader.state == .ready) {
            var request = server.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing => return,
                else => {
                    std.log.err("closing http connection: {t}", .{err});
                    return;
                },
            };
            self.handleRequest(&request) catch |err| {
                std.log.err("error handling {s}: {t}", .{ request.head.target, err });
                // The response may already be partly written; give up on
                // this connection rather than send a second response.
                return;
            };
        }
    }

    /// Handle one parsed HTTP request
    pub fn handleRequest(self: *Self, request: *Request) !void {
        const path = request.head.target;
        const method = request.head.method;

        if (self.config.log_requests) {
            std.log.info("{s} {s}", .{ @tagName(method), path });
        }

        // Handle OPTIONS preflight requests
        if (method == .OPTIONS) {
            return self.respond(request, .no_content, "", null);
        }

        // API key authentication if configured
        if (self.config.api_key) |expected_key| {
            const auth_header = findHeader(request, "authorization") orelse "";
            const bearer_prefix = "Bearer ";

            if (!std.mem.startsWith(u8, auth_header, bearer_prefix)) {
                return self.sendErrorResponse(request, .unauthorized, "Missing or invalid authorization header");
            }

            const provided_key = auth_header[bearer_prefix.len..];
            if (!std.mem.eql(u8, provided_key, expected_key)) {
                return self.sendErrorResponse(request, .unauthorized, "Invalid API key");
            }
        }

        // Route requests
        if (method == .GET) {
            if (std.mem.eql(u8, path, "/health")) {
                return self.handleHealth(request);
            } else if (std.mem.eql(u8, path, "/v1/models")) {
                return self.handleModels(request);
            }
        } else if (method == .POST) {
            if (std.mem.eql(u8, path, "/v1/chat/completions")) {
                return self.handleChatCompletions(request);
            } else if (std.mem.eql(u8, path, "/v1/completions")) {
                return self.handleCompletions(request);
            }
        }

        // 404 for unknown endpoints
        return self.sendErrorResponse(request, .not_found, "Endpoint not found");
    }

    fn findHeader(request: *const Request, name: []const u8) ?[]const u8 {
        var it = request.iterateHeaders();
        while (it.next()) |header| {
            if (std.ascii.eqlIgnoreCase(header.name, name)) return header.value;
        }
        return null;
    }

    const cors_headers = [_]http.Header{
        .{ .name = "access-control-allow-origin", .value = "*" },
        .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
        .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
    };

    /// Send a complete response with optional content type and CORS headers.
    fn respond(self: *Self, request: *Request, status: http.Status, body: []const u8, content_type: ?[]const u8) !void {
        var headers: [cors_headers.len + 1]http.Header = undefined;
        var n: usize = 0;
        if (content_type) |ct| {
            headers[n] = .{ .name = "content-type", .value = ct };
            n += 1;
        }
        if (self.config.enable_cors) {
            for (cors_headers) |h| {
                headers[n] = h;
                n += 1;
            }
        }
        try request.respond(body, .{ .status = status, .extra_headers = headers[0..n] });
    }

    fn respondJson(self: *Self, request: *Request, value: anytype) !void {
        const body = try std.json.Stringify.valueAlloc(self.allocator, value, .{ .emit_null_optional_fields = false });
        defer self.allocator.free(body);
        return self.respond(request, .ok, body, "application/json");
    }

    /// Read the request body (bounded by config.max_body_bytes)
    fn readBody(self: *Self, request: *Request) ![]u8 {
        var buffer: [4096]u8 = undefined;
        const reader = try request.readerExpectContinue(&buffer);
        return reader.allocRemaining(self.allocator, .limited(self.config.max_body_bytes)) catch |err| switch (err) {
            error.ReadFailed => return request.server.reader.body_err orelse error.ReadFailed,
            else => |e| return e,
        };
    }

    /// Health check endpoint
    fn handleHealth(self: *Self, request: *Request) !void {
        const health_response =
            \\{"status":"healthy","service":"zigllama","version":"1.0.0"}
        ;
        return self.respond(request, .ok, health_response, "application/json");
    }

    /// List available models endpoint
    fn handleModels(self: *Self, request: *Request) !void {
        const available = [_]ModelInfo{
            .{ .id = "llama-7b", .created = 1677610602, .owned_by = "zigllama" },
            .{ .id = "llama-13b", .created = 1677610602, .owned_by = "zigllama" },
            .{ .id = "gpt2-124m", .created = 1677610602, .owned_by = "zigllama" },
            .{ .id = "mistral-7b", .created = 1677610602, .owned_by = "zigllama" },
        };
        return self.respondJson(request, ModelListResponse{ .data = &available });
    }

    /// Chat completions endpoint (OpenAI compatible)
    fn handleChatCompletions(self: *Self, request: *Request) !void {
        const body = try self.readBody(request);
        defer self.allocator.free(body);

        // Parse JSON request
        const parsed = std.json.parseFromSlice(ChatCompletionRequest, self.allocator, body, .{ .ignore_unknown_fields = true }) catch |err| {
            std.log.warn("Failed to parse chat completion request: {t}", .{err});
            return self.sendErrorResponse(request, .bad_request, "Invalid JSON request");
        };
        defer parsed.deinit();

        const chat_request = parsed.value;

        // Convert chat messages to prompt
        const prompt = try self.convertChatToPrompt(chat_request.messages);
        defer self.allocator.free(prompt);

        // Generate response (demo text until a model is wired in)
        const generation_result = try self.generateText(prompt, chat_request);
        defer generation_result.deinit(self.allocator);

        // Handle streaming vs non-streaming
        if (chat_request.stream orelse false) {
            try self.sendStreamingChatResponse(request, chat_request, generation_result);
        } else {
            try self.sendChatResponse(request, chat_request, generation_result);
        }
    }

    /// Text completions endpoint
    fn handleCompletions(self: *Self, request: *Request) !void {
        const body = try self.readBody(request);
        defer self.allocator.free(body);

        const parsed = std.json.parseFromSlice(CompletionRequest, self.allocator, body, .{ .ignore_unknown_fields = true }) catch |err| {
            std.log.warn("Failed to parse completion request: {t}", .{err});
            return self.sendErrorResponse(request, .bad_request, "Invalid JSON request");
        };
        defer parsed.deinit();

        const completion_request = parsed.value;

        // Generate response (demo text until a model is wired in)
        const generation_result = try self.generateTextFromPrompt(completion_request.prompt, completion_request);
        defer generation_result.deinit(self.allocator);

        // Send response
        if (completion_request.stream orelse false) {
            try self.sendStreamingCompletionResponse(request, completion_request, generation_result);
        } else {
            try self.sendCompletionResponse(request, completion_request, generation_result);
        }
    }

    /// Convert chat messages to a single prompt string
    fn convertChatToPrompt(self: *Self, messages: []const ChatMessage) ![]u8 {
        // Convert OpenAI ChatMessage format to our internal format
        const template_messages = try self.allocator.alloc(chat_templates.ChatMessage, messages.len);
        defer self.allocator.free(template_messages);

        for (messages, 0..) |message, i| {
            template_messages[i] = chat_templates.ChatMessage{
                .role = message.role,
                .content = message.content,
                .name = null,
            };
        }

        // Validate conversation format
        if (!chat_templates.ChatTemplateUtils.validateConversation(template_messages)) {
            std.log.warn("Invalid conversation format detected", .{});
        }

        // Apply template based on default or detected model type
        const template_result = self.template_manager.applyTemplate(self.default_template, template_messages) catch |err| switch (err) {
            error.TemplateNotFound => {
                std.log.warn("Template {s} not found, falling back to ChatML", .{self.default_template.toString()});

                // Fallback to ChatML template
                try self.template_manager.loadTemplate(.ChatML);
                return try self.template_manager.applyTemplate(.ChatML, template_messages);
            },
            else => return err,
        };

        std.log.debug("Applied template {s} to conversation", .{self.default_template.toString()});
        return template_result;
    }

    /// Generate text using configured sampling strategy
    fn generateText(self: *Self, prompt: []const u8, request: ChatCompletionRequest) !GenerationResult {
        // Use advanced sampling if specified
        if (request.sampling_strategy) |strategy| {
            if (std.mem.eql(u8, strategy, "mirostat")) {
                const config = advanced_sampling.MirostatConfig{
                    .version = .V2,
                    .tau = request.mirostat_tau orelse 3.0,
                    .eta = 0.1,
                    .epsilon = 0.01,
                    .max_iterations = 10,
                };
                // Would use mirostat sampling here
                return try self.generateWithMirostat(prompt, config);
            } else if (std.mem.eql(u8, strategy, "typical")) {
                const config = advanced_sampling.TypicalConfig{
                    .mass = request.typical_mass orelse 0.9,
                    .min_tokens = 3,
                };
                return try self.generateWithTypical(prompt, config);
            }
        }

        // Use grammar constraints if specified
        if (request.grammar) |grammar_str| {
            return try self.generateWithGrammar(prompt, grammar_str);
        }

        // Default generation
        return try self.generateDefault(prompt, request);
    }

    fn generateTextFromPrompt(self: *Self, prompt: []const u8, request: CompletionRequest) !GenerationResult {
        // Similar to generateText but for completion requests
        return try self.generateDefault(prompt, @as(ChatCompletionRequest, .{
            .model = request.model,
            .messages = &.{},
            .max_tokens = request.max_tokens,
            .temperature = request.temperature,
            .top_p = request.top_p,
            .top_k = request.top_k,
        }));
    }

    // Generation method implementations
    fn generateWithMirostat(self: *Self, prompt: []const u8, config: advanced_sampling.MirostatConfig) !GenerationResult {
        _ = prompt;
        _ = config;
        // Placeholder - would implement actual Mirostat generation
        return GenerationResult{
            .text = try self.allocator.dupe(u8, "Generated with Mirostat sampling"),
            .tokens = &[_]u32{42},
            .finish_reason = "stop",
        };
    }

    fn generateWithTypical(self: *Self, prompt: []const u8, config: advanced_sampling.TypicalConfig) !GenerationResult {
        _ = prompt;
        _ = config;
        return GenerationResult{
            .text = try self.allocator.dupe(u8, "Generated with Typical sampling"),
            .tokens = &[_]u32{42},
            .finish_reason = "stop",
        };
    }

    fn generateWithGrammar(self: *Self, prompt: []const u8, grammar: []const u8) !GenerationResult {
        _ = prompt;
        _ = grammar;
        return GenerationResult{
            .text = try self.allocator.dupe(u8, "{\"response\": \"Generated with grammar constraints\"}"),
            .tokens = &[_]u32{42},
            .finish_reason = "stop",
        };
    }

    fn generateDefault(self: *Self, prompt: []const u8, request: ChatCompletionRequest) !GenerationResult {
        _ = prompt;
        _ = request;
        return GenerationResult{
            .text = try self.allocator.dupe(u8, "Hello! I'm ZigLlama, an educational AI assistant."),
            .tokens = &[_]u32{ 15496, 0, 40, 1, 76, 57014, 43, 84329, 11, 459, 16627, 15592, 18328 },
            .finish_reason = "stop",
        };
    }

    /// Send non-streaming chat response
    fn sendChatResponse(self: *Self, request: *Request, chat_request: ChatCompletionRequest, result: GenerationResult) !void {
        const request_id = try self.generateRequestId();
        defer self.allocator.free(request_id);

        const prompt_tokens: u32 = 10; // Placeholder until a tokenizer is wired in
        const completion_tokens: u32 = @intCast(result.tokens.len);
        const chat_response = ChatCompletionResponse{
            .id = request_id,
            .created = @intCast(std.time.timestamp()),
            .model = chat_request.model,
            .choices = &[_]ChatChoice{.{
                .index = 0,
                .message = ChatMessage{
                    .role = "assistant",
                    .content = result.text orelse "",
                },
                .finish_reason = result.finish_reason,
            }},
            .usage = TokenUsage{
                .prompt_tokens = prompt_tokens,
                .completion_tokens = completion_tokens,
                .total_tokens = prompt_tokens + completion_tokens,
            },
        };

        return self.respondJson(request, chat_response);
    }

    /// Server-sent events (SSE): one `data: <json>` event per chunk, then
    /// `data: [DONE]`, over a chunked HTTP response.
    fn sendEventStream(self: *Self, request: *Request, events: []const []const u8) !void {
        var buffer: [4096]u8 = undefined;
        var headers: [cors_headers.len + 2]http.Header = undefined;
        headers[0] = .{ .name = "content-type", .value = "text/event-stream" };
        headers[1] = .{ .name = "cache-control", .value = "no-cache" };
        var n: usize = 2;
        if (self.config.enable_cors) {
            for (cors_headers) |h| {
                headers[n] = h;
                n += 1;
            }
        }
        var body = try request.respondStreaming(&buffer, .{ .respond_options = .{ .extra_headers = headers[0..n] } });
        for (events) |event| {
            try body.writer.print("data: {s}\n\n", .{event});
        }
        try body.writer.writeAll("data: [DONE]\n\n");
        try body.end();
    }

    /// Send streaming chat response (the whole demo reply as one delta)
    fn sendStreamingChatResponse(self: *Self, request: *Request, chat_request: ChatCompletionRequest, result: GenerationResult) !void {
        const request_id = try self.generateRequestId();
        defer self.allocator.free(request_id);

        const chunk = StreamChunk{
            .id = request_id,
            .created = @intCast(std.time.timestamp()),
            .model = chat_request.model,
            .choices = &[_]StreamChoice{.{
                .index = 0,
                .delta = .{ .role = "assistant", .content = result.text orelse "" },
                .finish_reason = result.finish_reason,
            }},
        };
        const event = try std.json.Stringify.valueAlloc(self.allocator, chunk, .{ .emit_null_optional_fields = false });
        defer self.allocator.free(event);
        return self.sendEventStream(request, &.{event});
    }

    /// Send completion response
    fn sendCompletionResponse(self: *Self, request: *Request, completion_request: CompletionRequest, result: GenerationResult) !void {
        const request_id = try self.generateRequestId();
        defer self.allocator.free(request_id);

        const prompt_tokens: u32 = 10; // Placeholder until a tokenizer is wired in
        const completion_tokens: u32 = @intCast(result.tokens.len);
        const completion_response = CompletionResponse{
            .id = request_id,
            .created = @intCast(std.time.timestamp()),
            .model = completion_request.model,
            .choices = &[_]CompletionChoice{.{
                .text = result.text orelse "",
                .index = 0,
                .finish_reason = result.finish_reason,
            }},
            .usage = TokenUsage{
                .prompt_tokens = prompt_tokens,
                .completion_tokens = completion_tokens,
                .total_tokens = prompt_tokens + completion_tokens,
            },
        };

        return self.respondJson(request, completion_response);
    }

    fn sendStreamingCompletionResponse(self: *Self, request: *Request, completion_request: CompletionRequest, result: GenerationResult) !void {
        const request_id = try self.generateRequestId();
        defer self.allocator.free(request_id);

        const chunk = CompletionResponse{
            .id = request_id,
            .created = @intCast(std.time.timestamp()),
            .model = completion_request.model,
            .choices = &[_]CompletionChoice{.{
                .text = result.text orelse "",
                .index = 0,
                .finish_reason = result.finish_reason,
            }},
            .usage = .{ .prompt_tokens = 0, .completion_tokens = 0, .total_tokens = 0 },
        };
        const event = try std.json.Stringify.valueAlloc(self.allocator, chunk, .{ .emit_null_optional_fields = false });
        defer self.allocator.free(event);
        return self.sendEventStream(request, &.{event});
    }

    /// Send an OpenAI-style error response
    fn sendErrorResponse(self: *Self, request: *Request, status: http.Status, message: []const u8) !void {
        const ErrorBody = struct {
            @"error": struct {
                message: []const u8,
                type: []const u8,
                code: u16,
            },
        };
        const body = try std.json.Stringify.valueAlloc(self.allocator, ErrorBody{ .@"error" = .{
            .message = message,
            .type = "invalid_request_error",
            .code = @intFromEnum(status),
        } }, .{});
        defer self.allocator.free(body);
        return self.respond(request, status, body, "application/json");
    }

    /// Generate unique request ID
    fn generateRequestId(self: *Self) ![]u8 {
        const counter = self.request_counter.fetchAdd(1, .monotonic);
        const timestamp = std.time.timestamp();
        return std.fmt.allocPrint(self.allocator, "req_{x}_{d}", .{ timestamp, counter });
    }
};

/// Generation result structure
pub const GenerationResult = struct {
    text: ?[]const u8,
    tokens: []const u32,
    finish_reason: ?[]const u8,

    pub fn deinit(self: GenerationResult, allocator: Allocator) void {
        if (self.text) |text| {
            allocator.free(text);
        }
    }
};

/// Standalone server application
pub fn runServer(allocator: Allocator, config: ServerConfig) !void {
    var server = try ZigLlamaServer.init(allocator, config);
    defer server.deinit();

    // In a real implementation, would load model here
    std.log.info("⚠️  Note: Using demo responses. Load a model for real inference.", .{});

    try server.start();
}
