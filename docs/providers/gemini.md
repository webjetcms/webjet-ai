# Google Gemini provider

`GeminiProvider` implements text embeddings, text chat, text and multimodal generation,
image generation, and image editing through the Google Gemini REST API. Its
provider identifier is `gemini` when it is selected from a client containing
multiple providers.

This guide describes the WebJET AI adapter. The selected Gemini model must
support the requested input and output modalities. `listModels` does not filter
models by operation or capability.

Gemini ignores `store` for `TEXT` and image operations. `CHAT` uses Interactions
and requires explicit `store(true)` for provider-managed conversation context.
Supported image resolution and aspect-ratio controls are
published through `AiClient.imageOptions(...)`; Gemini image models do not
advertise portable `count` or `quality` controls.

## Capabilities

`client.capabilities("gemini", model)` describes adapter support without making a
request and accepts the optional `models/` prefix. Known image support comes from
the existing image-option catalogue; text/chat and embedding model support remains
unknown. Adapter streaming support does not establish model streaming support.

| Task | Request | Non-streaming call | `stream` | Important requirements |
| --- | --- | --- | --- | --- |
| Text generation or transformation | `AiRequest` with `TEXT` | `execute` | Yes | A non-blank model |
| Continue a text conversation | `AiRequest` with `CHAT` | `execute` | Yes | Explicit `store(true)`; optional `previousResponseId` from the same provider |
| Analyze text and media | `AiRequest` with `TEXT` | `execute` | Yes | A model that accepts the supplied media |
| Generate images | `AiRequest` with `GENERATE_IMAGE` | `execute` | Adapter allows it | A model that produces image output |
| Edit an image | `AiRequest` with `EDIT_IMAGE` | `execute` | Adapter allows it | A model that edits images and non-empty `inputMedia` |
| Create text embeddings | `EmbeddingRequest` | `embed` | No | A non-blank embedding model and at least one non-blank input |

Image-operation streaming uses Gemini's streaming endpoint, but actual support is
model-dependent. The stream listener receives only text fragments; generated
binary media is available in the returned `AiResponse` after completion.

## Response lifecycle

Since `2.1.0`, the optional lifecycle observer receives IDs from Interactions creation,
status, and completion events before completion validation. Repeated IDs are delivered
once; conflicting IDs fail the call. Non-streaming chat observes an ID after the JSON
body is read, even when validation later rejects an incomplete response. Known IDs
survive listener failures and cancellation through `AiProviderException.lifecycle()`.

Generation validation failures are `NOT_SUBMITTED`. Recognized Interactions request
error codes paired with their expected HTTP status establish `REJECTED`; ambiguous
errors, timeouts, and server failures remain `UNKNOWN` unless an ID was observed.
The `generateContent` API does not supply Interactions IDs. An early ID never advances
the host's successful continuation. See the [lifecycle contract](../../README.md#response-lifecycle-and-failed-attempts).

## Response deletion

Since `2.1.0`, `client.deleteResponse(responseId, config)` sends `DELETE /interactions/{id}`
under the configured API base, using the existing `x-goog-api-key` authentication,
trusted headers, and timeouts. Bases ending in `/models/` are supported just as
for chat. The ID is encoded as one path segment. A cancellation-token overload
aborts only that HTTP request; redirects and automatic retries remain disabled.

`DELETED` requires HTTP 200 or 204 with an empty body or empty JSON object, following
the [Gemini Interactions deletion contract](https://ai.google.dev/api/interactions-api).
`ALREADY_ABSENT` requires HTTP 404, a structured `not_found` code (or numeric 404
with status `NOT_FOUND`), and one of these exact resource-specific diagnostics:

- `Interaction not found.`
- `Interaction with id '<requested ID>' not found.`
- `Failed to get completed interaction: Result not found.`

Generic missing-route errors and other ambiguous responses remain failures.
Malformed, duplicate-key, trailing, oversized, and nonempty success responses
also fail. A timeout or cancellation cannot confirm whether remote deletion
occurred. The host owns conversation membership, retries, and local history
cleanup; this API deletes only the requested interaction.

## Configuration and client

```java
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Objects;

import com.webjetcms.ai.AiClient;
import com.webjetcms.ai.AiOperation;
import com.webjetcms.ai.AiProviderConfig;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;
import com.webjetcms.ai.BinaryContent;
import com.webjetcms.ai.EmbeddingOptions;
import com.webjetcms.ai.EmbeddingRequest;
import com.webjetcms.ai.EmbeddingResponse;
import com.webjetcms.ai.GeneratedMedia;
import com.webjetcms.ai.image.ImageOptions;
import com.webjetcms.ai.ModelInfo;
import com.webjetcms.ai.provider.gemini.GeminiProvider;

String apiKey = Objects.requireNonNull(
    System.getenv("GEMINI_API_KEY"),
    "GEMINI_API_KEY is required"
);
AiProviderConfig config = AiProviderConfig.builder(apiKey)
    .connectTimeout(Duration.ofSeconds(10))
    .responseTimeout(Duration.ofMinutes(2))
    .build();

try (AiClient client = AiClient.of(new GeminiProvider())) {
    // Execute requests from the examples below.
}
```

Every request snippet below is intended to run inside this `try` block while the
client is open. Because the client contains one provider, the examples use the
identifier-free methods.

The default base URI is
`https://generativelanguage.googleapis.com/v1beta/`. A custom HTTPS endpoint can
be supplied with `AiProviderConfig.Builder.baseUri(...)`. The API key is sent in
the `x-goog-api-key` header.

Model identifiers can be passed as either `model-name` or `models/model-name`;
the adapter removes the optional `models/` prefix.

Pass `AiRequest` directly to `AiClient` for generation operations. Request
preparation and prompt protection are automatic. Embeddings use the dedicated
`EmbeddingRequest` API shown below.

## Text request

```java
AiRequest request = AiRequest.builder()
    .operation(AiOperation.TEXT)
    .model("your-gemini-text-model")
    .instructions("Summarize the supplied source accurately.")
    .inputText(sourceText)
    .userPrompt("Use five bullet points.")
    .build();

AiResponse response = client.execute(request, config);
String result = response.text();
```

For `TEXT`, hardened `instructions` become Gemini `systemInstruction`.
`inputText` and `userPrompt` become protected user content parts. Optional
`inputMedia` is appended as Base64 `inlineData`.

## Chat

Use `AiOperation.CHAT` for text conversations through the `interactions` endpoint.
The [chat example](../../README.md#chat-and-conversation-continuation) also works
with `AiProviders.GEMINI` and a Gemini model that supports Interactions.
`previousResponseId` is sent as `previous_interaction_id`; the returned interaction
ID becomes `responseId()`. Omit the ID for a fresh conversation.

Each turn sends hardened `instructions` as `system_instruction` and the current
protected `inputText` and `userPrompt` as text input parts, requesting a text
response. Ordinary chat turns require `store(true)` and meaningful user/source text.
Binary input, image options, translation options, and continuation IDs on other
operations are rejected before transport.

Only `model_output` text is returned; thoughts and non-text content are excluded.
The interaction must finish as `completed` with a non-blank ID and usable text.
Streams must include `interaction.completed` after all steps stop. Function calls,
incomplete interactions, and malformed streams fail with `AiProviderException`.
`AiClient` removes echoed input blocks and retains usage and the interaction ID.

## Native function calling

Use `executeToolStep("gemini", request, config)` with `CHAT`, `store(true)` and a
model that supports Interactions functions. Offer the current functions through
`AiRequest.Builder.tools(...)`. Each step returns either an answer or one
`AiToolCall`. Validate and authorize the call in your application before executing it.
The adapter asks for one function at a time and rejects parallel calls as a group.

To continue, set `previousResponseId` to the returned interaction ID and supply
`new AiToolResult(call.callId(), call.name(), output)`. This sends both the
call ID and the original function name. A result alone is sufficient. Offer
tools again if the model can request another call. See the
[shared API example](openai.md#native-function-calling)
and [Gemini Interactions reference](https://aistudio.google.com/api-reference/interactions-api).

Set `reportRejectedToolCalls(true)` to receive a rejected call when a single offered
function in a `requires_action` interaction has a missing call ID or non-object
arguments. The step retains the interaction ID and usage. If the call ID exists,
return correction feedback using the rejected call’s ID and name. If the call
ID is missing, repeat the previous model request within the same attempt budget.
Ambiguous interactions, multiple calls and unoffered functions still fail.

Gemini can return HTTP 200 with a failed interaction. If it reports a single
`malformed_tool_call` error and a token total, an opted-in caller can recover
when the steps are absent, empty, or contain only `user_input` and `thought`
steps. The rejected step carries the interaction ID and token usage. Retry the
original request within the caller's attempt budget, retaining its original
continuation ID.

## Multimodal text request

Use `TEXT` when media is input and the expected response is text.

```java
AiRequest request = AiRequest.builder()
    .operation(AiOperation.TEXT)
    .model("your-gemini-multimodal-model")
    .instructions("Describe the supplied image accurately.")
    .userPrompt("Identify the main objects and their positions.")
    .inputMedia(BinaryContent.from(Path.of("photo.png"), "image/png"))
    .build();

AiResponse response = client.execute(request, config);
```

Only one `BinaryContent` can be supplied. Its MIME type and bytes are sent, but
its file name is not. The adapter does not validate model-specific MIME or size
limits.

## Streaming

```java
AiResponse completed = client.stream(
    request,
    config,
    System.out::print
);
```

The listener must not be null. It receives text deltas only. The returned response
contains the accumulated text, generated media, usage, and terminal finish reason.
A successful `TEXT` or image stream must end with Gemini's `STOP` finish reason;
`CHAT` uses the separate Interactions lifecycle described [above](#chat).

The adapter does not restrict streaming to `TEXT`, but image generation/editing
over the streaming endpoint still depends on the selected model.

## Text embeddings

Embeddings use the dedicated `EmbeddingRequest` and `embed` API rather than an
`AiOperation` value. Inputs are sent together through Gemini's
`batchEmbedContents` endpoint. `EmbeddingResponse.embeddings()` follows the
original input order, which Gemini preserves in its batch response.

```java
EmbeddingRequest request = EmbeddingRequest.builder()
    .model("gemini-embedding-2")
    .inputs(List.of("First text to index", "Second text to index"))
    .options(new EmbeddingOptions(768))
    .build();

EmbeddingResponse response = client.embed(request, config);
float[] firstVector = response.embeddings().get(0).values();
long inputTokens = response.usage().inputTokens();
```

Embedding inputs are sent unchanged. `AiClient` does not apply prompt-injection
protection to `EmbeddingRequest` because protection markers would become part of
the embedded content and change the resulting vectors. Apply host-specific
privacy or content policy before calling `embed`.

The model and every input must be non-blank. `EmbeddingOptions` accepts an
optional positive dimension count. Omit `.options(...)` from the builder to let
Gemini choose the vector width:

```java
EmbeddingRequest request = EmbeddingRequest.builder()
    .model("gemini-embedding-2")
    .inputs(List.of("Use the model's default vector size"))
    .build();
```

Starting with WebJET AI 1.1.1, an explicit dimension is sent as
`outputDimensionality` directly on every Gemini batch request item, matching the
Gemini API payload.

When dimensions are explicit, every returned vector must have exactly that
width. When they are omitted, the adapter infers a positive width from the first
vector and requires all remaining vectors to match. Empty, inconsistent,
non-numeric, or non-finite vectors fail with `AiProviderException`. The adapter
only requires a positive dimension; the selected Gemini model determines its
supported range.

Gemini returns reduced `gemini-embedding-001` vectors without unit-length
normalization, so the adapter normalizes results below 3072 dimensions.
`gemini-embedding-2` already normalizes reduced vectors and is returned
unchanged. The provider-neutral API does not expose Gemini task-type or title
parameters. For `gemini-embedding-2`, include any task instruction required by
the model directly in each input; the adapter sends it unchanged. Embedding
requests are non-streaming.

## Generate images

Use a model that supports image output. `inputText` and `userPrompt` are both
included in the request. Optional `inputMedia` can be supplied as reference input
when the selected model supports it. At least one of `instructions`, `inputText`,
or `userPrompt` must contain meaningful text; automatically injected security
rules do not satisfy this requirement.

```java
AiRequest request = AiRequest.builder()
    .operation(AiOperation.GENERATE_IMAGE)
    .model("gemini-3.1-flash-image")
    .instructions("Create an illustration from the supplied description.")
    .inputText("A red bicycle beside a lake at sunrise.")
    .userPrompt("Use a clean editorial style without text.")
    .imageOptions(ImageOptions.builder()
        .size("2K")
        .providerOption("aspectRatio", "16:9")
        .build())
    .build();

AiResponse response = client.execute(request, config);
List<GeneratedMedia> images = response.media();
```

The portable `size` value is sent as
`generationConfig.imageConfig.imageSize`; `aspectRatio` is sent to the same
`imageConfig` object. Gemini 2.5 Flash Image advertises aspect ratio only,
Gemini 3 Pro Image advertises 1K/2K/4K, and Gemini 3.1 Flash Image advertises
512/1K/2K/4K with its extended aspect-ratio set. Gemini 3.1 Flash Lite Image
advertises 1K and the same 14-value extended aspect-ratio set. Query the exact
alias and operation with `client.imageOptions(...)` instead of hardcoding these
choices.

## Edit an image

Editing requires non-empty `inputMedia`. Put the edit command in `instructions`
and/or `userPrompt`. `inputText` is intentionally ignored for `EDIT_IMAGE`, so a
CMS path or other host-side image identifier cannot leak as prompt text. At least
one of `instructions` or `userPrompt` must contain meaningful text.

```java
AiRequest request = AiRequest.builder()
    .operation(AiOperation.EDIT_IMAGE)
    .model("your-gemini-image-edit-model")
    .instructions("Edit the image while preserving its main subject.")
    .userPrompt("Replace the background with a mountain landscape.")
    .inputMedia(BinaryContent.from(Path.of("source.png"), "image/png"))
    .build();

AiResponse response = client.execute(request, config);
if (response.media().isEmpty()) {
    throw new IllegalStateException("Gemini did not return an edited image");
}
GeneratedMedia editedImage = response.media().get(0);
```

## `AiRequest` fields

This table covers `TEXT` and image requests; [chat](#chat) uses Interactions with
its own storage and text-only requirements. `previousResponseId` is rejected for
all operations in this table. Embeddings use `EmbeddingRequest` with separate
`model`, `inputs`, and `options` components.

| Field | `TEXT` | `GENERATE_IMAGE` | `EDIT_IMAGE` |
| --- | --- | --- | --- |
| `operation` | Use `TEXT` or omit it | Required value | Required value |
| `model` | Required | Required; must support image output | Required; must support editing |
| `instructions` | Trusted system instructions | Task text is sent as user content | Task text is sent as user content |
| `inputText` | Protected and sent | Protected and sent | Ignored |
| `userPrompt` | Protected and sent | Protected and sent | Protected and sent |
| `inputMedia` | Optional multimodal input | Optional reference input | Required and must contain bytes |
| `store` | Ignored | Ignored | Ignored |
| `imageOptions` | Ignored | Validated `size` and `aspectRatio` | Validated `size` and `aspectRatio` |

For image operations, the adapter keeps prompt-security rules in
`systemInstruction` and moves trusted task instructions into the user-content
parts expected by the image request.

If a `TEXT` request has no user content, the adapter adds a neutral fallback
instruction. Image generation and editing requests without a meaningful prompt
are rejected before transport.

## Models and responses

```java
List<ModelInfo> models = client.listModels(config);
```

The provider follows Gemini catalogue pagination, removes the `models/` prefix,
and sorts results by model identifier. The result does not describe whether a
model supports embeddings, text, image input, image output, or editing.

For `TEXT` and image operations, Gemini may return text and media in the same response:

- only the first response candidate is consumed;
- all text parts in that candidate are concatenated into `response.text()`;
- every valid inline-media part in that candidate becomes `GeneratedMedia`;
- usage is exposed through `response.usage()`;
- a present non-`STOP` finish reason, blocked prompt, missing candidate, or
  unusable response causes `AiProviderException`; streaming additionally requires
  a terminal `STOP`.

Image count is determined by the model response. Although all inline-media parts
from the first candidate are returned, Gemini does not advertise a request option
for count or quality through this adapter.

Saving returned media is optional:

```java
if (response.media().isEmpty()) {
    throw new IllegalStateException("Gemini did not return an image");
}
GeneratedMedia image = response.media().get(0);
String extension = image.suggestedFileExtension().orElse("bin");
Files.write(Path.of("result." + extension), image.data());
```
