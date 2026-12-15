package com.webjetcms.ai;

import java.util.Objects;

/**
 * Output from a caller-executed function, sent with the originating response's continuation ID.
 * @param callId ID of the originating tool call
 * @param name function name from the originating call, or null when only the ID is supplied
 * @param output untrusted result data as text or serialized JSON
 */
public record AiToolResult(String callId, String name, String output) {
    /**
     * Creates a result for providers that correlate functions using the call ID alone.
     * @param callId ID of the originating tool call
     * @param output untrusted result data as text or serialized JSON
     */
    public AiToolResult(String callId, String output) {
        this(callId, null, output);
    }

    /**
     * Validates the correlation ID, optional name, and result.
     * @param callId ID of the originating tool call
     * @param name function name from the originating call, or null when only the ID is supplied
     * @param output untrusted result data as text or serialized JSON
     */
    public AiToolResult {
        if (callId == null || callId.isBlank()) throw new IllegalArgumentException("Missing tool call ID");
        if (name != null && name.isBlank()) throw new IllegalArgumentException("Empty tool name");
        Objects.requireNonNull(output, "output");
    }

    @Override
    public String toString() {
        return "AiToolResult[redacted]";
    }
}
