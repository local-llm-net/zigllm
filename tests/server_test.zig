const std = @import("std");
const testing = std.testing;
const http_server = @import("zigllm").server.http_server;

test "HTTP server configuration" {
    const config = http_server.ServerConfig{
        .host = "127.0.0.1",
        .port = 8080,
        .api_key = "test-key",
        .max_concurrent_requests = 10,
        .request_timeout_ms = 30000,
        .enable_cors = true,
        .log_requests = false,
    };

    try testing.expect(std.mem.eql(u8, config.host, "127.0.0.1"));
    try testing.expect(config.port == 8080);
    try testing.expect(config.api_key != null);
    try testing.expect(config.max_concurrent_requests == 10);
    try testing.expect(config.enable_cors == true);
}

test "Chat completion request parsing" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const json_request =
        \\{
        \\  "model": "llama-7b",
        \\  "messages": [
        \\    {"role": "user", "content": "Hello"}
        \\  ],
        \\  "max_tokens": 100,
        \\  "temperature": 0.7,
        \\  "stream": false
        \\}
    ;

    const parsed = try std.json.parseFromSlice(http_server.ChatCompletionRequest, allocator, json_request, .{});
    defer parsed.deinit();

    const request = parsed.value;
    try testing.expect(std.mem.eql(u8, request.model, "llama-7b"));
    try testing.expect(request.messages.len == 1);
    try testing.expect(std.mem.eql(u8, request.messages[0].role, "user"));
    try testing.expect(std.mem.eql(u8, request.messages[0].content, "Hello"));
    try testing.expect(request.max_tokens.? == 100);
    try testing.expect(request.temperature.? == 0.7);
    try testing.expect(request.stream.? == false);
}

test "Completion request parsing" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const json_request =
        \\{
        \\  "model": "llama-7b",
        \\  "prompt": "The future of AI is",
        \\  "max_tokens": 50,
        \\  "temperature": 0.8,
        \\  "top_p": 0.9
        \\}
    ;

    const parsed = try std.json.parseFromSlice(http_server.CompletionRequest, allocator, json_request, .{});
    defer parsed.deinit();

    const request = parsed.value;
    try testing.expect(std.mem.eql(u8, request.model, "llama-7b"));
    try testing.expect(std.mem.eql(u8, request.prompt, "The future of AI is"));
    try testing.expect(request.max_tokens.? == 50);
    try testing.expect(request.temperature.? == 0.8);
    try testing.expect(request.top_p.? == 0.9);
}

test "Server initialization and cleanup" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const config = http_server.ServerConfig{
        .host = "127.0.0.1",
        .port = 8081, // Use different port for testing
        .api_key = null,
        .max_concurrent_requests = 5,
        .request_timeout_ms = 10000,
        .enable_cors = true,
        .log_requests = false,
    };

    var server = try http_server.ZigLlamaServer.init(allocator, config);
    defer server.deinit();

    try testing.expect(server.config.port == 8081);
    try testing.expect(server.config.max_concurrent_requests == 5);
}

test "Generation result management" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const test_text = try allocator.dupe(u8, "This is a test response");
    const test_tokens = [_]u32{ 1, 2, 3, 4, 5 };

    var result = http_server.GenerationResult{
        .text = test_text,
        .tokens = &test_tokens,
        .finish_reason = "stop",
    };

    try testing.expect(result.text != null);
    try testing.expect(result.tokens.len == 5);
    try testing.expect(std.mem.eql(u8, result.finish_reason.?, "stop"));

    result.deinit(allocator);
}

test "Model list response structure" {
    const models = [_]http_server.ModelInfo{
        .{
            .id = "llama-7b",
            .object = "model",
            .created = 1677649963,
            .owned_by = "zigllama",
        },
        .{
            .id = "gpt-2",
            .object = "model",
            .created = 1677649963,
            .owned_by = "zigllama",
        },
    };

    const model_list = http_server.ModelListResponse{
        .object = "list",
        .data = &models,
    };

    try testing.expect(std.mem.eql(u8, model_list.object, "list"));
    try testing.expect(model_list.data.len == 2);
    try testing.expect(std.mem.eql(u8, model_list.data[0].id, "llama-7b"));
    try testing.expect(std.mem.eql(u8, model_list.data[1].id, "gpt-2"));
}

test "Chat completion response structure" {
    const message = http_server.ChatMessage{
        .role = "assistant",
        .content = "Hello! How can I help you today?",
    };

    const choice = http_server.ChatChoice{
        .index = 0,
        .message = message,
        .finish_reason = "stop",
    };

    const usage = http_server.TokenUsage{
        .prompt_tokens = 10,
        .completion_tokens = 8,
        .total_tokens = 18,
    };

    const response = http_server.ChatCompletionResponse{
        .id = "chatcmpl-123",
        .created = 1677652288,
        .model = "llama-7b",
        .choices = &[_]http_server.ChatChoice{choice},
        .usage = usage,
    };

    try testing.expect(std.mem.eql(u8, response.id, "chatcmpl-123"));
    try testing.expect(std.mem.eql(u8, response.model, "llama-7b"));
    try testing.expect(response.choices.len == 1);
    try testing.expect(std.mem.eql(u8, response.choices[0].message.role, "assistant"));
    try testing.expect(response.usage.total_tokens == 18);
}

test "Advanced sampling parameters parsing" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const json_request =
        \\{
        \\  "model": "llama-7b",
        \\  "prompt": "Test prompt",
        \\  "temperature": 0.7,
        \\  "top_p": 0.9,
        \\  "top_k": 40,
        \\  "typical_p": 0.95,
        \\  "mirostat": 1,
        \\  "mirostat_tau": 5.0,
        \\  "mirostat_eta": 0.1,
        \\  "repetition_penalty": 1.1
        \\}
    ;

    const parsed = try std.json.parseFromSlice(http_server.CompletionRequest, allocator, json_request, .{});
    defer parsed.deinit();

    const request = parsed.value;
    try testing.expect(request.temperature.? == 0.7);
    try testing.expect(request.top_p.? == 0.9);
    try testing.expect(request.top_k.? == 40);
    try testing.expect(request.typical_p.? == 0.95);
    try testing.expect(request.mirostat.? == 1);
    try testing.expect(request.mirostat_tau.? == 5.0);
    try testing.expect(request.mirostat_eta.? == 0.1);
    try testing.expect(request.repetition_penalty.? == 1.1);
}

test "Grammar constraint support" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const json_request =
        \\{
        \\  "model": "llama-7b",
        \\  "prompt": "Generate a JSON object",
        \\  "grammar": "{\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\"}}}",
        \\  "grammar_type": "json_schema"
        \\}
    ;

    const parsed = try std.json.parseFromSlice(http_server.CompletionRequest, allocator, json_request, .{});
    defer parsed.deinit();

    const request = parsed.value;
    try testing.expect(request.grammar != null);
    try testing.expect(request.grammar_type != null);
    try testing.expect(std.mem.eql(u8, request.grammar_type.?, "json_schema"));
}

/// Feed raw HTTP/1.1 requests to the server through in-memory streams (no
/// sockets) and return everything it wrote back.
fn roundTrip(server: *http_server.ZigLlamaServer, raw_requests: []const u8) ![]u8 {
    var in: std.Io.Reader = .fixed(raw_requests);
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    errdefer out.deinit();
    server.serveStream(&in, &out.writer);
    return out.toOwnedSlice();
}

test "HTTP round trip over in-memory streams" {
    const allocator = testing.allocator;
    var server = try http_server.ZigLlamaServer.init(allocator, .{ .log_requests = false });
    defer server.deinit();

    const chat_body =
        \\{"model":"llama-7b","messages":[{"role":"user","content":"Hello"}],"unknown_field":1}
    ;
    const requests = "GET /health HTTP/1.1\r\nhost: x\r\n\r\n" ++
        "GET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n" ++
        std.fmt.comptimePrint("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {d}\r\n\r\n", .{chat_body.len}) ++ chat_body ++
        "POST /v1/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 8\r\n\r\nnot json" ++
        "GET /nope HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n";

    const output = try roundTrip(&server, requests);
    defer allocator.free(output);

    // Five responses, in order. Each status line follows the previous
    // response's body directly (no separator), so search rather than split.
    var statuses: std.ArrayList([]const u8) = .empty;
    defer statuses.deinit(allocator);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, output, pos, "HTTP/1.1 ")) |start| {
        const end = std.mem.indexOfPos(u8, output, start, "\r\n").?;
        try statuses.append(allocator, output[start..end]);
        pos = end;
    }
    try testing.expectEqual(@as(usize, 5), statuses.items.len);
    try testing.expectEqualStrings("HTTP/1.1 200 OK", statuses.items[0]);
    try testing.expectEqualStrings("HTTP/1.1 200 OK", statuses.items[1]);
    try testing.expectEqualStrings("HTTP/1.1 200 OK", statuses.items[2]);
    try testing.expectEqualStrings("HTTP/1.1 400 Bad Request", statuses.items[3]);
    try testing.expectEqualStrings("HTTP/1.1 404 Not Found", statuses.items[4]);

    try testing.expect(std.mem.indexOf(u8, output, "\"status\":\"healthy\"") != null);
    try testing.expect(std.mem.indexOf(u8, output, "\"object\":\"list\"") != null);
    try testing.expect(std.mem.indexOf(u8, output, "\"object\":\"chat.completion\"") != null);
    try testing.expect(std.mem.indexOf(u8, output, "access-control-allow-origin: *") != null);
}

test "API key is enforced" {
    const allocator = testing.allocator;
    var server = try http_server.ZigLlamaServer.init(allocator, .{ .api_key = "secret", .log_requests = false });
    defer server.deinit();

    const output = try roundTrip(&server, "GET /health HTTP/1.1\r\nhost: x\r\n\r\n" ++
        "GET /health HTTP/1.1\r\nhost: x\r\nauthorization: Bearer secret\r\nconnection: close\r\n\r\n");
    defer allocator.free(output);

    const first = std.mem.indexOf(u8, output, "HTTP/1.1 401 Unauthorized").?;
    const second = std.mem.lastIndexOf(u8, output, "HTTP/1.1 200 OK").?;
    try testing.expect(first < second);
}

test "Streaming chat completion uses server-sent events" {
    const allocator = testing.allocator;
    var server = try http_server.ZigLlamaServer.init(allocator, .{ .log_requests = false });
    defer server.deinit();

    const body =
        \\{"model":"llama-7b","messages":[{"role":"user","content":"Hi"}],"stream":true}
    ;
    const output = try roundTrip(&server, std.fmt.comptimePrint("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: {d}\r\nconnection: close\r\n\r\n", .{body.len}) ++ body);
    defer allocator.free(output);

    try testing.expect(std.mem.indexOf(u8, output, "content-type: text/event-stream") != null);
    try testing.expect(std.mem.indexOf(u8, output, "data: {\"id\":") != null);
    try testing.expect(std.mem.indexOf(u8, output, "\"object\":\"chat.completion.chunk\"") != null);
    try testing.expect(std.mem.indexOf(u8, output, "data: [DONE]") != null);
}
