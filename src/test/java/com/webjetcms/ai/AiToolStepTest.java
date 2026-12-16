package com.webjetcms.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;

import com.fasterxml.jackson.databind.ObjectMapper;

class AiToolStepTest {
    private final AiResponse response = new AiResponse(null, List.of(), TokenUsage.EMPTY, "requires_action", "turn");

    @Test
    void correlatesProviderAndHostValidationFailures() {
        var malformed = new AiToolStep(response, null, new AiToolStep.RejectedCall("call", "lookup"));
        var wrongType = new AiToolStep(response, new AiToolCall("call", "lookup", "{}"));
        var expected = new AiToolStep.ContinueWithResult("turn", new AiToolResult("call", "lookup", "expected integer"));
        assertEquals(expected, malformed.correction("expected integer"));
        assertEquals(expected, wrongType.correction("expected integer"));
        assertEquals(AiToolStep.RejectionCause.INVALID_ARGUMENTS, malformed.rejectedCall().cause());
        var missing = new AiToolStep(response, null, new AiToolStep.RejectedCall(" ", "lookup"));
        assertEquals(AiToolStep.RejectionCause.MISSING_CALL_ID, missing.rejectedCall().cause());
        assertInstanceOf(AiToolStep.RepeatRequest.class, missing.correction("retry"));
        assertThrows(IllegalStateException.class, () -> new AiToolStep(response, null).correction("retry"));
    }

    @ParameterizedTest
    @NullAndEmptySource
    @ValueSource(strings = " ")
    void correctsRejectedCallsWithMissingOrBlankNames(String name) {
        var step = new AiToolStep(response, null, new AiToolStep.RejectedCall("call", name));
        assertNull(step.rejectedCall().name());
        assertEquals(new AiToolStep.ContinueWithResult("turn", new AiToolResult("call", "retry")), step.correction("retry"));
    }

    @Test
    void rejectsCallIdsThatContradictTheRejectionCause() {
        assertThrows(IllegalArgumentException.class, () ->
            new AiToolStep.RejectedCall("call", "lookup", AiToolStep.RejectionCause.MISSING_CALL_ID));
        assertThrows(IllegalArgumentException.class, () ->
            new AiToolStep.RejectedCall("call", null, AiToolStep.RejectionCause.MALFORMED_TOOL_CALL));
    }

    @Test
    void restoresRejectedCallsSavedWithoutACause() throws IOException {
        var mapper = new ObjectMapper();
        var withId = mapper.readValue("{\"callId\":\"abc\"}", AiToolStep.RejectedCall.class);
        assertEquals("abc", withId.callId());
        assertEquals(AiToolStep.RejectionCause.INVALID_ARGUMENTS, withId.cause());
        var withoutId = mapper.readValue("{\"callId\":null}", AiToolStep.RejectedCall.class);
        assertEquals(AiToolStep.RejectionCause.MISSING_CALL_ID, withoutId.cause());
    }

    @ParameterizedTest
    @NullAndEmptySource
    @ValueSource(strings = " ")
    void repeatsRequestWhenResponseIdIsUnavailable(String responseId) {
        var incomplete = new AiResponse(null, List.of(), TokenUsage.EMPTY, "requires_action", responseId);
        var rejected = new AiToolStep(incomplete, null, new AiToolStep.RejectedCall("call", "lookup"));
        var executable = new AiToolStep(incomplete, new AiToolCall("call", "lookup", "{}"));
        assertInstanceOf(AiToolStep.RepeatRequest.class, rejected.correction("retry"));
        assertInstanceOf(AiToolStep.RepeatRequest.class, executable.correction("retry"));
    }

    @Test
    void selectsDiscoveredToolsInPermittedOrder() {
        var a = new AiTool("a", "", "{}");
        var b = new AiTool("b", "", "{}");
        var hidden = new AiTool("hidden", "", "{}");
        assertEquals(List.of(b, a), AiTool.selectOffered(List.of(b, hidden, a), AiTool::name,
            List.of("a"), List.of("b", "a", "removed")));
    }
}
