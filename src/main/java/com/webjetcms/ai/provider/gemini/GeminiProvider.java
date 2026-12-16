package com.webjetcms.ai.provider.gemini;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.Set;

import org.apache.http.HttpEntity;
import org.apache.http.client.config.RequestConfig;
import org.apache.http.client.methods.CloseableHttpResponse;
import org.apache.http.client.methods.HttpDelete;
import org.apache.http.client.methods.HttpGet;
import org.apache.http.client.methods.HttpPost;
import org.apache.http.client.methods.HttpRequestBase;
import org.apache.http.entity.ContentType;
import org.apache.http.entity.StringEntity;
import org.apache.http.impl.client.CloseableHttpClient;
import org.apache.http.impl.client.HttpClients;
import org.apache.http.util.EntityUtils;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.webjetcms.ai.AiCancellationToken;
import com.webjetcms.ai.AiLifecycleListener;
import com.webjetcms.ai.AiCapabilities;
import com.webjetcms.ai.AiCapabilities.Continuation;
import com.webjetcms.ai.AiCapabilities.Operation;
import com.webjetcms.ai.AiCapabilities.Support;
import com.webjetcms.ai.AiOperation;
import com.webjetcms.ai.AiProvider;
import com.webjetcms.ai.AiProviderConfig;
import com.webjetcms.ai.AiProviderException;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;
import com.webjetcms.ai.AiResponseDeletion;
import com.webjetcms.ai.AiStreamListener;
import com.webjetcms.ai.AiTool;
import com.webjetcms.ai.AiToolStep;
import com.webjetcms.ai.BinaryContent;
import com.webjetcms.ai.EmbeddingOptions;
import com.webjetcms.ai.EmbeddingRequest;
import com.webjetcms.ai.EmbeddingResponse;
import com.webjetcms.ai.EmbeddingVector;
import com.webjetcms.ai.image.ImageOptionDefinition;
import com.webjetcms.ai.image.ImageOptions;
import com.webjetcms.ai.ModelInfo;
import com.webjetcms.ai.TokenUsage;
import com.webjetcms.ai.internal.CancellationSupport;
import com.webjetcms.ai.internal.LifecycleSupport;
import com.webjetcms.ai.internal.ResponseDeletionSupport;
import com.webjetcms.ai.internal.ChatRequestValidator;
import com.webjetcms.ai.internal.ImageOptionValidator;
import com.webjetcms.ai.internal.ToolJson;
import com.webjetcms.ai.security.PromptInjectionDefense;
import com.webjetcms.ai.security.PromptInjectionDefense.UntrustedSource;

/**
 * Framework-neutral Google Gemini REST provider for generation, chat, and embeddings.
 * Reuse the provider's pooled HTTP client and close the provider when it is no longer needed.
 */
public final class GeminiProvider implements AiProvider {

    /** Stable provider identifier used by {@code AiClient}. */
    public static final String PROVIDER_ID = "gemini";

    /** Default base URI for the Google Gemini REST API. */
    public static final URI DEFAULT_BASE_URI = URI.create(
        "https://generativelanguage.googleapis.com/v1beta/"
    );

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final ContentType JSON_UTF_8 = ContentType.create("application/json", StandardCharsets.UTF_8);
    private static final int MAX_CONNECTIONS = 100;
    private static final int MAX_CONNECTIONS_PER_ROUTE = 20;

    private enum ResponseMode { STANDARD, STREAM, TOOL_STEP }

    private final CloseableHttpClient httpClient;

    /** Creates a Gemini provider backed by a reusable, pooled Apache HTTP client. */
    public GeminiProvider() {
        this(HttpClients.custom()
            .useSystemProperties()
            .disableAutomaticRetries()
            .disableRedirectHandling()
            .disableCookieManagement()
            .setMaxConnTotal(MAX_CONNECTIONS)
            .setMaxConnPerRoute(MAX_CONNECTIONS_PER_ROUTE)
            .build());
    }

    GeminiProvider(CloseableHttpClient httpClient) {
        this.httpClient = Objects.requireNonNull(httpClient, "httpClient");
    }

    @Override
    public String id() {
        return PROVIDER_ID;
    }

    @Override
    public List<ModelInfo> listModels(AiProviderConfig config) throws AiProviderException {
        return invokeAtBoundary(config, AiCancellationToken.none(), () -> listModelsInternal(config));
    }

    @Override
    public AiResponseDeletion deleteResponse(String responseId, AiProviderConfig config) throws AiProviderException {
        return deleteResponse(responseId, config, AiCancellationToken.none());
    }

    @Override
    public AiResponseDeletion deleteResponse(
        String responseId, AiProviderConfig config, AiCancellationToken token
    ) throws AiProviderException {
        return invokeAtBoundary(config, token, () -> deleteResponseInternal(responseId, config, token));
    }

    /** Deletes one Interactions resource, requiring the documented empty success or explicit resource absence. */
    private AiResponseDeletion deleteResponseInternal(
        String responseId, AiProviderConfig config, AiCancellationToken token
    ) throws AiProviderException {
        requireConfigured(config);
        HttpDelete request = new HttpDelete(URI.create(interactionsUri(config).toString()
            + "/" + ResponseDeletionSupport.encodedId(PROVIDER_ID, responseId)));
        configure(request, config, false);
        try (AiCancellationToken.Registration cancellation = token.onCancel(request::abort);
             CloseableHttpResponse response = httpClient.execute(request)) {
            int status = response.getStatusLine().getStatusCode();
            String payload;
            try {
                payload = ResponseDeletionSupport.readBody(response.getEntity());
            } catch (ResponseDeletionSupport.ResponseTooLargeException exception) {
                throw new AiProviderException(PROVIDER_ID, status, exception.getMessage(), null,
                    isRetryable(status), exception);
            }
            JsonNode body;
            try {
                body = payload.isBlank() ? MAPPER.createObjectNode() : ResponseDeletionSupport.readObject(payload);
            } catch (IOException exception) {
                if (isSuccessful(status) == false) {
                    throw responseFailure(status, payload, "Gemini response deletion failed.");
                }
                throw invalidResponse(status, "Gemini did not confirm response deletion.", payload, exception);
            }
            if ((status == 200 || status == 204) && body.isEmpty()) {
                return AiResponseDeletion.DELETED;
            }
            if (status == 404 && isDeletedInteractionAbsent(body.path("error"), responseId)) {
                return AiResponseDeletion.ALREADY_ABSENT;
            }
            if (isSuccessful(status) == false) {
                throw responseFailure(status, payload, "Gemini response deletion failed.");
            }
            throw invalidResponse(status, "Gemini did not confirm response deletion.", payload, null);
        } catch (IOException exception) {
            throw transportFailure("Gemini response deletion was not confirmed.", exception);
        }
    }

    /** Generic NOT_FOUND codes require an exact diagnostic identifying a missing interaction. */
    private static boolean isDeletedInteractionAbsent(JsonNode error, String responseId) {
        boolean notFound = "not_found".equals(error.path("code").asText())
            || (error.path("code").isIntegralNumber() && error.path("code").canConvertToInt()
                && error.path("code").intValue() == 404
                && "NOT_FOUND".equals(error.path("status").asText()));
        String message = error.path("message").asText();
        return notFound && ("Interaction not found.".equals(message)
            || "Failed to get completed interaction: Result not found.".equals(message)
            || ("Interaction with id '" + responseId + "' not found.").equals(message));
    }

    @Override
    public Map<String, ImageOptionDefinition> imageOptions(String model, AiOperation operation) {
        AiProvider.super.imageOptions(model, operation);
        return GeminiImageOptions.definitions(normalizeModelId(model), operation);
    }

    @Override
    public AiCapabilities capabilities(String model) {
        AiProvider.super.capabilities(model);
        String normalizedModel = normalizeModelId(model);
        Support generation = GeminiImageOptions.definitions(normalizedModel, AiOperation.GENERATE_IMAGE).isEmpty()
            ? Support.UNKNOWN : Support.SUPPORTED;
        Support editing = GeminiImageOptions.definitions(normalizedModel, AiOperation.EDIT_IMAGE).isEmpty()
            ? Support.UNKNOWN : Support.SUPPORTED;
        return new AiCapabilities(Map.of(
            AiOperation.TEXT, new Operation(
                Support.SUPPORTED, Support.UNKNOWN, Support.SUPPORTED, Continuation.NONE),
            AiOperation.CHAT, new Operation(
                Support.SUPPORTED, Support.UNKNOWN, Support.SUPPORTED, Continuation.PROVIDER_STORAGE_REQUIRED),
            AiOperation.GENERATE_IMAGE, new Operation(
                Support.SUPPORTED, generation, Support.SUPPORTED, Continuation.NONE),
            AiOperation.EDIT_IMAGE, new Operation(
                Support.SUPPORTED, editing, Support.SUPPORTED, Continuation.NONE)
        ), Support.SUPPORTED, Support.UNKNOWN, Support.SUPPORTED);
    }

    /**
     * Loads every catalogue page and rejects repeated pagination tokens.
     *
     * @param config credentials, endpoint, and transport settings
     * @return immutable model list sorted by identifier
     * @throws AiProviderException if configuration, transport, or catalogue parsing fails
     */
    private List<ModelInfo> listModelsInternal(AiProviderConfig config) throws AiProviderException {
        requireConfigured(config);
        List<ModelInfo> result = new ArrayList<>();
        Set<String> seenPageTokens = new HashSet<>();
        String pageToken = null;

        while (true) {
            HttpGet request = new HttpGet(modelsCollectionUri(config, pageToken));
            configure(request, config, false);

            String payload;
            int statusCode;
            try (CloseableHttpResponse response = httpClient.execute(request)) {
                payload = entityAsString(response.getEntity());
                statusCode = response.getStatusLine().getStatusCode();
                if (isSuccessful(statusCode) == false) {
                    throw responseFailure(statusCode, payload, "Unable to list Gemini models.");
                }
            } catch (IOException exception) {
                throw transportFailure("Unable to list Gemini models.", exception);
            }

            try {
                if (payload.isBlank()) {
                    throw new IOException("Gemini returned an empty model catalogue.");
                }
                JsonNode root = MAPPER.readTree(payload);
                JsonNode models = root.path("models");
                if (models.isArray() == false) {
                    throw new IOException("Gemini model response does not contain a models array.");
                }
                for (JsonNode model : models) {
                    String id = normalizeModelId(model.path("name").asText(""));
                    if (id.isBlank()) {
                        continue;
                    }
                    result.add(new ModelInfo(id, model.path("displayName").asText(id)));
                }

                String nextPageToken = root.path("nextPageToken").asText(null);
                if (isNotBlank(nextPageToken) == false) {
                    break;
                }
                if (seenPageTokens.add(nextPageToken) == false) {
                    throw new IOException("Gemini returned a repeated model catalogue page token.");
                }
                pageToken = nextPageToken;
            } catch (IOException | RuntimeException exception) {
                throw invalidResponse(statusCode, "Unable to parse the Gemini model catalogue.", payload, exception);
            }
        }

        result.sort(Comparator.comparing(ModelInfo::id));
        return List.copyOf(result);
    }

    @Override
    public boolean supportsToolCalling(String model) { return true; }

    @Override
    public AiToolStep executeToolStep(AiRequest request, AiProviderConfig config, AiCancellationToken token,
            AiLifecycleListener listener) throws AiProviderException {
        var lifecycle = new LifecycleSupport(PROVIDER_ID, listener);
        return lifecycle.callStep(config, token, () -> generate(request, config, ResponseMode.TOOL_STEP, null, token, lifecycle));
    }

    @Override
    public AiResponse execute(AiRequest request, AiProviderConfig config) throws AiProviderException {
        return execute(request, config, AiCancellationToken.none());
    }

    @Override
    public AiResponse execute(AiRequest request, AiProviderConfig config, AiCancellationToken token)
        throws AiProviderException {
        return execute(request, config, token, AiLifecycleListener.none());
    }

    @Override
    public AiResponse execute(
        AiRequest request, AiProviderConfig config, AiCancellationToken token, AiLifecycleListener lifecycleListener
    ) throws AiProviderException {
        LifecycleSupport lifecycle = new LifecycleSupport(PROVIDER_ID, lifecycleListener);
        return lifecycle.call(config, token, () -> generate(request, config, ResponseMode.STANDARD, null, token, lifecycle).response());
    }

    @Override
    public AiResponse stream(
        AiRequest request,
        AiProviderConfig config,
        AiStreamListener listener
    ) throws AiProviderException {
        return stream(request, config, listener, AiCancellationToken.none());
    }

    @Override
    public AiResponse stream(
        AiRequest request,
        AiProviderConfig config,
        AiStreamListener listener,
        AiCancellationToken token
    ) throws AiProviderException {
        return stream(request, config, listener, token, AiLifecycleListener.none());
    }

    @Override
    public AiResponse stream(
        AiRequest request, AiProviderConfig config, AiStreamListener listener,
        AiCancellationToken token, AiLifecycleListener lifecycleListener
    ) throws AiProviderException {
        LifecycleSupport lifecycle = new LifecycleSupport(PROVIDER_ID, lifecycleListener);
        return lifecycle.call(config, token, () -> generate(
            request, config, ResponseMode.STREAM, CancellationSupport.listener(PROVIDER_ID, token, listener), token, lifecycle
        ).response());
    }

    /**
     * Executes generation or chat using either a complete JSON response or an SSE stream.
     * Cancellation aborts this request without closing the shared HTTP client.
     *
     * @param request generation or chat request to validate and send
     * @param config credentials, endpoint, and transport settings
     * @param mode response format and supported actions for this entry point
     * @param listener fragment recipient, required only for streaming
     * @param token non-null cancellation token for this call
     * @param lifecycle per-call lifecycle tracker
     * @return generated content and metadata, including a continuation ID for chat
     * @throws AiProviderException if validation, transport, parsing, or listener delivery fails
     */
    private AiToolStep generate(
        AiRequest request,
        AiProviderConfig config,
        ResponseMode mode,
        AiStreamListener listener,
        AiCancellationToken token,
        LifecycleSupport lifecycle
    ) throws AiProviderException {
        requireConfigured(config);
        validateRequest(request, mode == ResponseMode.TOOL_STEP);
        boolean stream = mode == ResponseMode.STREAM;
        if (stream && listener == null) {
            throw new AiProviderException(PROVIDER_ID, "Gemini stream listener is required.");
        }

        boolean chat = request.operation() == AiOperation.CHAT;
        HttpPost post = new HttpPost(chat
            ? interactionsUri(config)
            : operationUri(config, request.model(), stream ? "streamGenerateContent" : "generateContent", stream));
        configure(post, config, true);
        if (stream) {
            post.setHeader("Accept", "text/event-stream");
            post.setHeader("Accept-Encoding", "identity");
        }
        post.setEntity(new StringEntity((chat
            ? buildChatRequestBody(request, stream)
            : buildRequestBody(request)).toString(), JSON_UTF_8));

        String failureMessage = stream ? "Gemini streaming generation failed." : "Gemini generation failed.";
        lifecycle.submitting(token);
        try (AiCancellationToken.Registration cancellation = token.onCancel(post::abort);
            CloseableHttpResponse response = httpClient.execute(post)) {
            int statusCode = response.getStatusLine().getStatusCode();
            String payload = stream ? null : entityAsString(response.getEntity());
            if (isSuccessful(statusCode) == false) {
                String errorPayload = stream ? entityAsString(response.getEntity()) : payload;
                trackRejection(lifecycle, statusCode, errorPayload);
                throw responseFailure(statusCode, errorPayload, failureMessage);
            }

            try {
                if (stream == false) {
                    if (mode == ResponseMode.TOOL_STEP) {
                        return GeminiInteractionsParser.parseStep(payload, lifecycle, request.tools(), request.reportRejectedToolCalls());
                    }
                    return chat ? GeminiInteractionsParser.parseChatStep(payload, lifecycle)
                        : new AiToolStep(GeminiResponseParser.parse(payload), null);
                }
                HttpEntity entity = response.getEntity();
                if (entity == null) {
                    throw new AiProviderException(PROVIDER_ID, "Gemini returned an empty stream.");
                }
                try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(entity.getContent(), StandardCharsets.UTF_8)
                )) {
                    AiResponse streamed = chat
                        ? GeminiInteractionsParser.parseStream(reader, listener, lifecycle)
                        : GeminiResponseParser.parseStream(reader, listener);
                    return new AiToolStep(streamed, null);
                }
            } catch (IOException exception) {
                throw new AiProviderException(
                    PROVIDER_ID,
                    statusCode,
                    exception.getMessage(),
                    payload,
                    false,
                    exception
                );
            }
        } catch (IOException exception) {
            throw transportFailure(failureMessage, exception);
        }
    }

    /** Classifies only documented request-rejection codes paired with their expected HTTP status. */
    private static void trackRejection(LifecycleSupport lifecycle, int status, String payload) {
        try {
            JsonNode root = MAPPER.reader().with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .with(JsonParser.Feature.STRICT_DUPLICATE_DETECTION).readTree(payload);
            if (root == null || root.hasNonNull("id") || root.hasNonNull("interaction")) return;
            String code = root.path("error").path("code").asText();
            boolean rejected = switch (status) {
                case 400 -> Set.of("invalid_request", "failed_precondition", "parameter_unknown").contains(code);
                case 401 -> "authentication".equals(code);
                case 402 -> "payment_required".equals(code);
                case 403 -> "permission_denied".equals(code);
                case 404 -> Set.of("not_found", "model_not_found").contains(code);
                case 416 -> "out_of_range".equals(code);
                case 429 -> Set.of("rate_limit_exceeded", "quota_exceeded", "too_many_requests").contains(code);
                default -> false;
            };
            if (rejected) lifecycle.rejected();
        } catch (IOException ignored) {
            // An unrecognized error body leaves the submission outcome unknown.
        }
    }

    @Override
    public EmbeddingResponse embed(EmbeddingRequest request, AiProviderConfig config)
        throws AiProviderException {
        return invokeAtBoundary(config, AiCancellationToken.none(), () -> embedInternal(request, config));
    }

    /**
     * Requests a batch of embeddings and validates the returned vectors.
     *
     * @param request input texts, model, and optional output dimensions
     * @param config credentials, endpoint, and transport settings
     * @return embeddings in input order with available usage metadata
     * @throws AiProviderException if validation, transport, or response parsing fails
     */
    private EmbeddingResponse embedInternal(EmbeddingRequest request, AiProviderConfig config)
        throws AiProviderException {
        requireConfigured(config);
        EmbeddingOptions options = requireEmbeddingRequest(request);
        Integer dimensions = options.dimensions();
        ObjectNode body = MAPPER.createObjectNode();
        ArrayNode requests = body.putArray("requests");
        String modelResource = "models/" + normalizeModelId(request.model());
        for (String input : request.inputs()) {
            ObjectNode item = requests.addObject();
            item.put("model", modelResource);
            item.putObject("content").putArray("parts").addObject().put("text", input);
            if (dimensions != null) {
                item.put("outputDimensionality", dimensions);
            }
        }

        HttpPost post = new HttpPost(operationUri(
            config,
            request.model(),
            "batchEmbedContents",
            false
        ));
        configure(post, config, true);
        post.setEntity(new StringEntity(body.toString(), JSON_UTF_8));

        try (CloseableHttpResponse response = httpClient.execute(post)) {
            String payload = entityAsString(response.getEntity());
            int statusCode = response.getStatusLine().getStatusCode();
            if (isSuccessful(statusCode) == false) {
                throw responseFailure(statusCode, payload, "Gemini embedding request failed.");
            }
            try {
                return parseEmbeddingResponse(
                    request.model(),
                    request.inputs().size(),
                    payload,
                    dimensions,
                    statusCode
                );
            } catch (IOException exception) {
                throw invalidResponse(
                    statusCode,
                    "Unable to parse the Gemini embedding response.",
                    payload,
                    exception
                );
            }
        } catch (IOException exception) {
            throw transportFailure("Gemini embedding request failed.", exception);
        }
    }

    /**
     * Validates embedding counts, dimensions, and finite values, normalizing reduced Gemini embedding-001 vectors.
     *
     * @param model requested model identifier
     * @param expectedCount number of input texts
     * @param payload original JSON response body
     * @param requestedDimensions required vector size, or {@code null} to infer it from the first vector
     * @param statusCode HTTP status retained in validation failures
     * @return validated vectors in response order and prompt-token usage
     * @throws IOException if JSON decoding fails
     * @throws AiProviderException if the embedding payload is invalid or normalization fails
     */
    private static EmbeddingResponse parseEmbeddingResponse(
        String model,
        int expectedCount,
        String payload,
        Integer requestedDimensions,
        int statusCode
    ) throws IOException, AiProviderException {
        JsonNode root = MAPPER.readTree(payload);
        JsonNode embeddings = root == null ? null : root.get("embeddings");
        if (embeddings == null || embeddings.isArray() == false || embeddings.size() != expectedCount) {
            throw invalidResponse(
                statusCode,
                "Gemini returned an unexpected number of embeddings.",
                payload,
                null
            );
        }

        List<EmbeddingVector> vectors = new ArrayList<>(expectedCount);
        int dimensions = requestedDimensions == null ? -1 : requestedDimensions;
        for (JsonNode embedding : embeddings) {
            JsonNode values = embedding.get("values");
            int actual = values != null && values.isArray() ? values.size() : 0;
            if (actual < 1) {
                throw invalidResponse(
                    statusCode,
                    "Gemini returned an empty embedding vector.",
                    payload,
                    null
                );
            }
            if (dimensions < 0) {
                dimensions = actual;
            } else if (actual != dimensions) {
                throw invalidResponse(
                    statusCode,
                    "Gemini returned " + actual + " embedding dimensions, expected " + dimensions + ".",
                    payload,
                    null
                );
            }
            float[] vector = new float[dimensions];
            for (int index = 0; index < dimensions; index++) {
                JsonNode value = values.get(index);
                if (value.isNumber() == false) {
                    throw invalidResponse(
                        statusCode,
                        "Gemini embedding response contains a non-numeric value.",
                        payload,
                        null
                    );
                }
                float parsedValue = value.floatValue();
                if (Float.isFinite(parsedValue) == false) {
                    throw invalidResponse(
                        statusCode,
                        "Gemini embedding response contains a non-finite value.",
                        payload,
                        null
                    );
                }
                vector[index] = parsedValue;
            }
            if (isReducedGeminiEmbedding001(model, dimensions)) {
                normalize(vector, statusCode, payload);
            }
            vectors.add(new EmbeddingVector(vector));
        }

        long inputTokens = root.path("usageMetadata").path("promptTokenCount").asLong(0);
        TokenUsage usage = new TokenUsage(inputTokens, 0, inputTokens, null);
        return new EmbeddingResponse(vectors, usage);
    }

    private static boolean isReducedGeminiEmbedding001(String model, int dimensions) {
        return dimensions < 3072 && "gemini-embedding-001".equals(normalizeModelId(model));
    }

    /**
     * Normalizes a nonzero vector to unit Euclidean length in place.
     *
     * @param vector finite embedding values to normalize
     * @param statusCode HTTP status retained in validation failures
     * @param payload original response retained for diagnostics
     * @throws AiProviderException if the vector has a zero or non-finite norm
     */
    private static void normalize(float[] vector, int statusCode, String payload)
        throws AiProviderException {
        double sumOfSquares = 0;
        for (float value : vector) {
            double doubleValue = value;
            sumOfSquares += doubleValue * doubleValue;
        }
        if (sumOfSquares <= 0 || Double.isFinite(sumOfSquares) == false) {
            throw invalidResponse(
                statusCode,
                "Gemini embedding response contains a vector that cannot be normalized.",
                payload,
                null
            );
        }

        double norm = Math.sqrt(sumOfSquares);
        if (norm <= 0 || Double.isFinite(norm) == false) {
            throw invalidResponse(
                statusCode,
                "Gemini embedding response contains a vector that cannot be normalized.",
                payload,
                null
            );
        }
        for (int index = 0; index < vector.length; index++) {
            vector[index] = (float) (vector[index] / norm);
        }
    }

    /**
     * Builds an Interactions payload with protected text, optional function calls and stored history.
     *
     * @param request validated chat request, optionally containing a previous interaction ID
     * @param stream whether to request streaming output
     * @return Interactions request body with hardened instructions
     */
    static ObjectNode buildChatRequestBody(AiRequest request, boolean stream) {
        ObjectNode root = MAPPER.createObjectNode();
        root.put("model", normalizeModelId(request.model()));
        String instructions = PromptInjectionDefense.hardenChatInstructions(request.instructions());
        if (!request.tools().isEmpty()) {
            instructions += "\nRequest at most one function per turn. Wait for its result before requesting another.";
            ArrayNode tools = root.putArray("tools");
            for (AiTool tool : request.tools()) {
                ObjectNode declaration = tools.addObject().put("type", "function").put("name", tool.name());
                if (tool.description() != null) declaration.put("description", tool.description());
                declaration.set("parameters", ToolJson.object(tool.inputSchema()));
            }
        } else {
            root.putArray("response_format").addObject().put("type", "text").put("mime_type", "text/plain");
        }
        root.put("system_instruction", instructions);
        root.put("store", request.store());
        root.put("stream", stream);
        if (request.previousResponseId() != null) {
            root.put("previous_interaction_id", request.previousResponseId());
        }
        ArrayNode text = MAPPER.createArrayNode();
        addChatInput(text, request.inputText(), UntrustedSource.INPUT_TEXT);
        addChatInput(text, request.userPrompt(), UntrustedSource.USER_PROMPT);
        if (request.toolResult() == null) {
            root.set("input", text);
        } else {
            ArrayNode input = root.putArray("input");
            var result = request.toolResult();
            ObjectNode step = input.addObject().put("type", "function_result").put("call_id", result.callId());
            if (result.name() != null) {
                step.put("name", result.name());
                step.putArray("result").addObject().put("type", "text").put("text", result.output());
            } else {
                step.put("result", result.output());
            }
            if (!text.isEmpty()) input.addObject().put("type", "user_input").set("content", text);
        }
        return root;
    }

    private static void addChatInput(ArrayNode input, String value, UntrustedSource source) {
        if (PromptInjectionDefense.hasUntrustedText(value, source)) {
            input.addObject().put("type", "text").put("text",
                PromptInjectionDefense.protectUntrustedText(value, source).protectedText());
        }
    }

    /**
     * Builds a generateContent payload with protected text, optional media, and operation-specific options.
     *
     * @param request validated text or image request
     * @return request body with separated system instructions and user content
     */
    static ObjectNode buildRequestBody(AiRequest request) {
        ObjectNode root = MAPPER.createObjectNode();
        ArrayNode contents = root.putArray("contents");
        ObjectNode userContent = contents.addObject();
        userContent.put("role", "user");
        ArrayNode parts = userContent.putArray("parts");

        if (request.operation() == AiOperation.TEXT) {
            addProtectedTextPart(parts, request.inputText(), UntrustedSource.INPUT_TEXT);
        } else {
            addTextPart(parts, PromptInjectionDefense.getTaskInstructions(request.instructions()));
            if (request.operation() == AiOperation.GENERATE_IMAGE) {
                addProtectedTextPart(parts, request.inputText(), UntrustedSource.INPUT_TEXT);
            }
        }
        addProtectedTextPart(parts, request.userPrompt(), UntrustedSource.USER_PROMPT);
        addMediaPart(parts, request.inputMedia());
        if (parts.isEmpty() && request.operation() == AiOperation.TEXT) {
            addTextPart(parts, "Apply the task instructions to the provided data.");
        }

        String systemInstructions = request.operation() == AiOperation.TEXT
            ? PromptInjectionDefense.hardenSystemInstructions(request.instructions())
            : PromptInjectionDefense.getSecurityInstructions(request.instructions());
        if (isNotBlank(systemInstructions)) {
            ObjectNode systemInstruction = root.putObject("systemInstruction");
            systemInstruction.putArray("parts").addObject().put("text", systemInstructions);
        }

        String modality = request.operation() == AiOperation.TEXT ? "TEXT" : "IMAGE";
        ObjectNode generationConfig = root.putObject("generationConfig");
        generationConfig.putArray("responseModalities").add(modality);
        if (request.operation() != AiOperation.TEXT) {
            Map<String, Object> imageOptions = ImageOptionValidator.suppliedValues(
                request.imageOptions()
            );
            if (imageOptions.isEmpty() == false) {
                ObjectNode imageConfig = generationConfig.putObject("imageConfig");
                imageOptions.forEach((key, value) -> imageConfig.put(
                    ImageOptions.SIZE.equals(key) ? "imageSize" : key,
                    String.valueOf(value)
                ));
            }
        }
        return root;
    }

    private static void addTextPart(ArrayNode parts, String value) {
        if (isNotBlank(value)) {
            parts.addObject().put("text", value);
        }
    }

    private static void addProtectedTextPart(
        ArrayNode parts,
        String value,
        UntrustedSource source
    ) {
        addTextPart(
            parts,
            PromptInjectionDefense.protectUntrustedText(value, source).protectedText()
        );
    }

    private static void addMediaPart(ArrayNode parts, BinaryContent media) {
        if (media == null || media.data().length == 0) {
            return;
        }
        ObjectNode inlineData = parts.addObject().putObject("inlineData");
        inlineData.put("mimeType", media.mediaType());
        inlineData.put("data", Base64.getEncoder().encodeToString(media.data()));
    }

    /**
     * Applies transport settings and trusted headers before setting required Gemini headers.
     *
     * @param request HTTP request to configure
     * @param config credentials, timeouts, and trusted headers
     * @param hasJsonBody whether to set the JSON content type
     */
    private void configure(HttpRequestBase request, AiProviderConfig config, boolean hasJsonBody) {
        request.setConfig(requestConfig(config));
        for (Entry<String, String> header : config.trustedHeaders().entrySet()) {
            request.setHeader(header.getKey(), header.getValue());
        }
        request.setHeader("x-goog-api-key", config.apiKey());
        request.setHeader("Accept", "application/json");
        if (hasJsonBody) {
            request.setHeader("Content-Type", JSON_UTF_8.toString());
        }
    }

    private static RequestConfig requestConfig(AiProviderConfig config) {
        return RequestConfig.custom()
            .setConnectTimeout(config.connectTimeoutMillis())
            .setConnectionRequestTimeout(config.connectTimeoutMillis())
            .setSocketTimeout(config.responseTimeoutMillis())
            .build();
    }

    /**
     * Resolves the model collection base while accepting an already-suffixed models URI.
     *
     * @param config configuration containing an optional custom endpoint
     * @return models base URI with a trailing slash
     */
    private static URI modelsBaseUri(AiProviderConfig config) {
        URI baseUri = config.baseUri() == null ? DEFAULT_BASE_URI : config.baseUri();
        String value = baseUri.toString();
        if (value.endsWith("/") == false) {
            value += "/";
        }
        if (URI.create(value).getPath().endsWith("/models/")) {
            return URI.create(value);
        }
        return URI.create(value).resolve("models/");
    }

    /**
     * Builds a catalogue page URI with an encoded pagination token.
     *
     * @param config configuration containing an optional custom endpoint
     * @param pageToken next-page token, or {@code null} for the first page
     * @return catalogue URI requesting up to 1,000 models
     */
    private static URI modelsCollectionUri(AiProviderConfig config, String pageToken) {
        String modelsUri = modelsBaseUri(config).toString();
        StringBuilder value = new StringBuilder(modelsUri.substring(0, modelsUri.length() - 1))
            .append("?pageSize=1000");
        if (isNotBlank(pageToken)) {
            value.append("&pageToken=").append(encodeUriValue(pageToken));
        }
        return URI.create(value.toString());
    }

    private static URI interactionsUri(AiProviderConfig config) {
        return modelsBaseUri(config).resolve("../interactions");
    }

    /**
     * Builds a model-operation URI, encoding each model path segment separately.
     *
     * @param config configuration containing an optional custom endpoint
     * @param model model identifier, optionally prefixed with {@code models/}
     * @param operation Gemini operation suffix
     * @param sse whether to request SSE transport with {@code alt=sse}
     * @return URI for the requested model operation
     */
    private static URI operationUri(
        AiProviderConfig config,
        String model,
        String operation,
        boolean sse
    ) {
        String normalizedModel = normalizeModelId(model);
        StringBuilder value = new StringBuilder(modelsBaseUri(config).toString());
        String[] segments = normalizedModel.split("/");
        for (int i = 0; i < segments.length; i++) {
            if (i > 0) {
                value.append('/');
            }
            value.append(encodeUriValue(segments[i]));
        }
        value.append(':').append(operation);
        if (sse) {
            value.append("?alt=sse");
        }
        return URI.create(value.toString());
    }

    private static String encodeUriValue(String value) {
        return URLEncoder.encode(value, StandardCharsets.UTF_8).replace("+", "%20");
    }

    private static String normalizeModelId(String model) {
        String normalized = model == null ? "" : model.trim();
        if (normalized.startsWith("models/")) {
            normalized = normalized.substring("models/".length());
        }
        return normalized;
    }

    /**
     * Validates the model, chat constraints, and operation-specific image requirements.
     *
     * @param request request to validate
     * @param nativeTools whether the selected entry point accepts function calls
     * @throws AiProviderException if the request, prompt, media, or image options are invalid
     */
    private static void validateRequest(AiRequest request, boolean nativeTools) throws AiProviderException {
        if (request == null) {
            throw new AiProviderException(PROVIDER_ID, "Gemini request is required.");
        }
        ChatRequestValidator.validate(PROVIDER_ID, request, nativeTools);
        if (isNotBlank(normalizeModelId(request.model())) == false) {
            throw new AiProviderException(PROVIDER_ID, "Gemini model is required.");
        }
        if (request.operation() == AiOperation.CHAT) {
            return;
        }
        if (request.operation() == AiOperation.EDIT_IMAGE
            && (request.inputMedia() == null || request.inputMedia().data().length == 0)) {
            throw new AiProviderException(PROVIDER_ID, "Gemini image editing requires input media.");
        }
        if ((request.operation() == AiOperation.GENERATE_IMAGE
            || request.operation() == AiOperation.EDIT_IMAGE)
            && hasMeaningfulImagePrompt(request) == false) {
            throw new AiProviderException(PROVIDER_ID, "Gemini image prompt is required.");
        }
        if (request.operation() != AiOperation.TEXT) {
            ImageOptionValidator.validate(
                PROVIDER_ID,
                normalizeModelId(request.model()),
                request.operation(),
                request.imageOptions(),
                GeminiImageOptions.definitions(
                    normalizeModelId(request.model()),
                    request.operation()
                )
            );
        }
    }

    /**
     * Checks for task instructions or meaningful prompt data, excluding {@code inputText} for image editing.
     *
     * @param request image request to inspect
     * @return whether content beyond the security instructions defines an image task
     */
    private static boolean hasMeaningfulImagePrompt(AiRequest request) {
        return PromptInjectionDefense.hasTaskInstructions(request.instructions())
            || PromptInjectionDefense.hasUntrustedText(
                request.userPrompt(),
                UntrustedSource.USER_PROMPT
            )
            || (request.operation() == AiOperation.GENERATE_IMAGE
                && PromptInjectionDefense.hasUntrustedText(
                    request.inputText(),
                    UntrustedSource.INPUT_TEXT
                ));
    }

    /**
     * Validates the embedding model and every input before returning the request options.
     *
     * @param request embedding request to validate
     * @return configured embedding options
     * @throws AiProviderException if the request, model, or input texts are missing or blank
     */
    private static EmbeddingOptions requireEmbeddingRequest(EmbeddingRequest request)
        throws AiProviderException {
        if (request == null) {
            throw new AiProviderException(PROVIDER_ID, "Gemini embedding request is required.");
        }
        if (isNotBlank(normalizeModelId(request.model())) == false) {
            throw new AiProviderException(PROVIDER_ID, "Gemini embedding model is required.");
        }
        if (request.inputs().isEmpty()) {
            throw new AiProviderException(PROVIDER_ID, "At least one Gemini embedding input is required.");
        }
        for (String input : request.inputs()) {
            if (isNotBlank(input) == false) {
                throw new AiProviderException(PROVIDER_ID, "Gemini embedding inputs must not be blank.");
            }
        }
        return request.options();
    }

    private static void requireConfigured(AiProviderConfig config) throws AiProviderException {
        if (config == null || config.isConfigured() == false) {
            throw new AiProviderException(PROVIDER_ID, "Gemini API key is not configured.");
        }
    }

    private static String entityAsString(HttpEntity entity) throws IOException {
        return entity == null ? "" : EntityUtils.toString(entity, StandardCharsets.UTF_8);
    }

    private static boolean isSuccessful(int statusCode) {
        return statusCode >= 200 && statusCode < 300;
    }

    /**
     * Builds an HTTP failure using the provider error message and status-based retry classification.
     *
     * @param statusCode unsuccessful HTTP status
     * @param payload original response body retained for diagnostics
     * @param fallbackMessage message used when the body contains no usable error description
     * @return failure awaiting credential redaction at the public boundary
     */
    private static AiProviderException responseFailure(int statusCode, String payload, String fallbackMessage) {
        String message = extractErrorMessage(payload);
        if (message == null || message.isBlank()) {
            message = fallbackMessage;
        }
        return new AiProviderException(
            PROVIDER_ID,
            statusCode,
            "(" + statusCode + ") " + message,
            payload,
            isRetryable(statusCode)
        );
    }

    /**
     * Extracts an error message from a JSON object or the first element of a response array.
     *
     * @param payload response body to inspect
     * @return nonblank error message, or {@code null} when absent or undecodable
     */
    private static String extractErrorMessage(String payload) {
        if (payload == null || payload.isBlank()) {
            return null;
        }
        try {
            JsonNode root = MAPPER.readTree(payload);
            if (root.isArray() && root.isEmpty() == false) {
                root = root.get(0);
            }
            String message = root.path("error").path("message").asText(null);
            return isNotBlank(message) ? message : null;
        } catch (IOException ignored) {
            return null;
        }
    }

    private static boolean isRetryable(int statusCode) {
        return statusCode == 408 || statusCode == 429 || statusCode >= 500;
    }

    private static AiProviderException transportFailure(String message, IOException exception) {
        return new AiProviderException(PROVIDER_ID, -1, message, null, true, exception);
    }

    /**
     * Applies cancellation checks and redacts credentials before a failure leaves the provider.
     * Unexpected runtime failures are wrapped as provider exceptions.
     *
     * @param config configuration whose API key and trusted-header values must be redacted
     * @param token non-null cancellation token checked before and after the call
     * @param call operation to run within the provider boundary
     * @param <T> operation result type
     * @return operation result when cancellation has not been observed
     * @throws AiProviderException if cancelled or the operation fails, with configured secrets redacted
     */
    private static <T> T invokeAtBoundary(
        AiProviderConfig config, AiCancellationToken token, CancellationSupport.Call<T> call
    ) throws AiProviderException {
        try {
            return CancellationSupport.call(PROVIDER_ID, token, call);
        } catch (AiProviderException exception) {
            throw exception.redactSecrets(config);
        } catch (RuntimeException exception) {
            throw new AiProviderException(PROVIDER_ID, "Unexpected Gemini provider failure", exception)
                .redactSecrets(config);
        }
    }

    private static AiProviderException invalidResponse(
        int statusCode,
        String message,
        String payload,
        Throwable cause
    ) {
        return new AiProviderException(PROVIDER_ID, statusCode, message, payload, false, cause);
    }

    private static boolean isNotBlank(String value) {
        return value != null && value.isBlank() == false;
    }

    @Override
    public void close() throws IOException {
        httpClient.close();
    }
}
