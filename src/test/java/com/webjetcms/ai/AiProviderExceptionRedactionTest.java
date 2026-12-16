package com.webjetcms.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTimeout;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.time.Duration;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import com.fasterxml.jackson.databind.ObjectMapper;

class AiProviderExceptionRedactionTest {
    private static final ObjectMapper JSON = new ObjectMapper();

    @Test
    void redactsEscapedDiagnosticsAtTheSizeLimitAndDiscardsLargerOnes() {
        AiProviderConfig config = AiProviderConfig.builder("tenant/secret").build();
        String escaped = "tenant\\/secret";
        String padding = "a".repeat(256 * 1024 - escaped.length());
        assertEquals(padding, config.redactSensitiveValue(padding + escaped));
        assertEquals("", config.redactSensitiveValue(padding + escaped + "x"));
    }

    @ParameterizedTest
    @ValueSource(strings = {"x", "u0074enant/secret"})
    void discardsExcessiveEscapeNestingWithinBoundedTime(String suffix) throws Exception {
        String raw = "{\"error\":\"" + "\\" + "u005c".repeat(20_000) + suffix + "\"}";
        JSON.readTree(raw);
        AiProviderConfig config = AiProviderConfig.builder("api-key")
            .trustedHeader("X-Tenant", "tenant/secret")
            .build();
        AiProviderException failure = assertTimeout(Duration.ofSeconds(2), () ->
            new AiProviderException("provider", 400, raw, raw, false).redactSecrets(config));

        assertEquals("", failure.getMessage());
        assertEquals("", failure.rawResponse());
        assertEquals("provider", failure.providerId());
    }

    @Test
    void discardsDiagnosticsWhenRepeatedRemovalKeepsFormingCredentials() {
        String raw = "before " + "A".repeat(20_000) + "B".repeat(20_000) + " after";
        AiProviderConfig config = AiProviderConfig.builder("AB").build();
        AiProviderException failure = assertTimeout(Duration.ofSeconds(2), () ->
            new AiProviderException("provider", 400, "failure", raw, false).redactSecrets(config));

        assertEquals("", failure.rawResponse());
        assertEquals("failure", failure.getMessage());
    }

    @ParameterizedTest
    @ValueSource(strings = {
        "tenant\\/secret",
        "\\u0074enant\\u002Fsecret",
        "tenant\\u002f\\u0073ecret",
        "\\u0074\\u0065\\u006e\\u0061\\u006e\\u0074\\u002f\\u0073\\u0065\\u0063\\u0072\\u0065\\u0074"
    })
    void removesJsonEscapedCredentialsFromDiagnosticsAndSerialization(String encoded) throws Exception {
        String secret = "tenant/secret";
        for (AiProviderConfig config : new AiProviderConfig[] {
            AiProviderConfig.builder(secret).build(),
            AiProviderConfig.builder(secret).trustedHeader("X-Tenant", "tenant").build(),
            AiProviderConfig.builder(secret).trustedHeader("X-Tenant", "2").build(),
            AiProviderConfig.builder("api-key").trustedHeader("X-Tenant", secret).build()
        }) {
            String raw = "{\"error\":{\"message\":\"before " + encoded + " after\"},\"safe\":\"keep\"}";
            AiProviderException failure = new AiProviderException("provider", 400, encoded, raw, false,
                new IllegalArgumentException("Invalid JSON fragment: " + encoded)).redactSecrets(config);
            assertEquals("", failure.getMessage());
            assertEquals("before  after", JSON.readTree(failure.rawResponse()).path("error").path("message").textValue());
            assertEquals("keep", JSON.readTree(failure.rawResponse()).path("safe").textValue());
            assertFalse(failure.getCause().getMessage().contains(encoded));
            assertFalse(failure.getCause().getMessage().contains(secret));

            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
                output.writeObject(failure);
            }
            try (ObjectInputStream input = new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
                AiProviderException restored = (AiProviderException) input.readObject();
                assertEquals(failure.rawResponse(), restored.rawResponse());
                assertEquals("", restored.getMessage());
            }

            String nested = JSON.writeValueAsString(raw);
            AiProviderException nestedFailure = new AiProviderException("provider", 400, "failure", nested, false)
                .redactSecrets(config);
            String decodedNested = JSON.readTree(nestedFailure.rawResponse()).textValue();
            assertEquals("before  after", JSON.readTree(decodedNested).path("error").path("message").textValue());
        }
    }
}
