package com.webjetcms.ai;

import java.util.Objects;

/**
 * Completed model step. A caller executes an authorized call and continues using its result.
 * @param response generated text, usage and the provider response ID
 * @param toolCall executable function, or null for an answer or rejection
 * @param rejectedCall malformed call reported to an opted-in host, or null
 */
public record AiToolStep(AiResponse response, AiToolCall toolCall, RejectedCall rejectedCall) {
    /**
     * Creates an answer or executable call.
     * @param response generated text, usage and the provider response ID
     * @param toolCall requested function, or null when the model has answered
     */
    public AiToolStep(AiResponse response, AiToolCall toolCall) {
        this(response, toolCall, null);
    }

    /**
     * Creates a completed step with at most one call outcome.
     * @param response provider response for this step
     * @param toolCall requested function, or {@code null} for an answer or rejection
     * @param rejectedCall rejected function call, or {@code null} for an answer or executable call
     */
    public AiToolStep {
        if (toolCall != null && rejectedCall != null) throw new IllegalArgumentException("A rejected call cannot execute");
        Objects.requireNonNull(response, "response");
    }

    /** Next model request after an unexecuted native tool call. The caller owns retry and usage limits. */
    public sealed interface Recovery permits RepeatRequest, ContinueWithResult {}

    /** Retry the original request, retaining its input, preceding response ID and any preceding tool result. */
    public record RepeatRequest() implements Recovery {}

    /**
     * Return corrective feedback on the interaction which requested the function.
     * @param previousResponseId originating provider response ID
     * @param result named result containing the host's corrective feedback
     */
    public record ContinueWithResult(String previousResponseId, AiToolResult result) implements Recovery {
        /**
         * Validates the continuation pair.
         * @param previousResponseId non-blank ID of the response that requested the tool call
         * @param result non-null tool result containing the host's corrective feedback
         */
        public ContinueWithResult {
            if (previousResponseId == null || previousResponseId.isBlank()) throw new IllegalArgumentException("Missing response ID");
            Objects.requireNonNull(result, "result");
        }
    }

    /**
     * Prepares recovery for a provider-rejected call or a call rejected by the host before execution.
     * @param feedback host validation message
     * @return the correlated result, or an instruction to repeat the previous request if the call or response ID is missing
     * @throws IllegalStateException if this step was a final answer
     */
    public Recovery correction(String feedback) {
        Objects.requireNonNull(feedback, "feedback");
        if (toolCall == null && rejectedCall == null) throw new IllegalStateException("A final answer has no call to correct");
        String callId = toolCall == null ? rejectedCall.callId() : toolCall.callId();
        String responseId = response.responseId();
        if (callId == null || responseId == null || responseId.isBlank()) return new RepeatRequest();
        String name = toolCall == null ? rejectedCall.name() : toolCall.name();
        return new ContinueWithResult(responseId, new AiToolResult(callId, name, feedback));
    }

    /** Reason the provider could not deliver an executable tool call. */
    public enum RejectionCause {
        /** A function was present without a usable correlation ID. */
        MISSING_CALL_ID,
        /** The function arguments were not a single valid JSON object. */
        INVALID_ARGUMENTS,
        /** The provider rejected generation before emitting any function-call step. */
        MALFORMED_TOOL_CALL
    }

    /**
     * An unexecuted function decision reported by the provider.
     * @param callId provider ID for returning corrective feedback, or null when the call had no usable ID
     * @param name offered function name, or null when the provider supplies only the call ID
     * @param cause provider rejection category
     */
    public record RejectedCall(String callId, String name, RejectionCause cause) {
        /**
         * Creates a rejection for a function step returned by the provider.
         * @param callId correlation ID if available
         * @param name function name if available
         */
        public RejectedCall(String callId, String name) {
            this(callId, name, null);
        }

        /**
         * Creates a rejection with only a call ID.
         * @param callId provider call ID, or null if none was supplied
         */
        public RejectedCall(String callId) {
            this(callId, null);
        }

        /**
         * Normalizes a blank correlation ID or function name to null and infers an omitted cause for legacy records.
         * @param callId provider call ID, or {@code null} if none was supplied
         * @param name offered function name, or null when only the ID is supplied
         * @param cause provider rejection category, or null to infer it from the call ID
         * @throws IllegalArgumentException if a non-blank call ID conflicts with the rejection cause
         */
        public RejectedCall {
            if (callId != null && callId.isBlank()) callId = null;
            if (name != null && name.isBlank()) name = null;
            if (cause == null) cause = callId == null ? RejectionCause.MISSING_CALL_ID : RejectionCause.INVALID_ARGUMENTS;
            if (callId != null && cause != RejectionCause.INVALID_ARGUMENTS) {
                throw new IllegalArgumentException("Unexpected call ID for rejection cause");
            }
        }

        @Override
        public String toString() { return "RejectedCall[redacted]"; }

        /** {@return a correction that does not include model-generated arguments} */
        public String reason() {
            return switch (cause) {
                case MISSING_CALL_ID -> "The function call had no call ID. Generate a new function call.";
                case INVALID_ARGUMENTS -> "Function arguments must be a single JSON object. Escape quotes and newlines inside string values.";
                case MALFORMED_TOOL_CALL -> "The provider reported malformed_tool_call before emitting a function call.";
            };
        }
    }
}
