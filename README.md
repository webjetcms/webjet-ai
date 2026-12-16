# WebJET AI

WebJET AI is a framework-neutral Java library for communicating with OpenAI,
Google Gemini, and OpenRouter, with optional local embedding, translation, and
text-generation runtimes. It provides provider-neutral request and response types,
streaming support, image operations, text embeddings, model discovery, and
prompt-security utilities without requiring Spring, a servlet container, a database,
or WebJET CMS.

## Requirements

- Java 17 or newer
- Gradle or Maven for dependency management

## Installation

Gradle:

```groovy
repositories {
    mavenCentral()
}

dependencies {
    implementation 'com.webjetcms:webjet-ai:2.2.1'
}
```

Maven:

```xml
<dependency>
    <groupId>com.webjetcms</groupId>
    <artifactId>webjet-ai</artifactId>
    <version>2.2.1</version>
</dependency>
```

The optional local runtime is available as the separate
`com.webjetcms:webjet-ai-local:2.2.1` artifact. Cloud-provider applications only
need the core `webjet-ai` dependency shown above.

### Upgrading from 2.2.0

Update `webjet-ai` and, if used, `webjet-ai-local` to `2.2.1`. Existing tool
constructors remain available. For Gemini tool results, pass the function name
alongside the call ID with `new AiToolResult(call.callId(), call.name(), output)`.
If you persist these records in a fixed schema or use record patterns, account
for the new `name` component on `AiToolResult` and the new `name` and `cause`
components on `AiToolStep.RejectedCall`. These fields also participate in equality.

OpenAI streaming refusals now raise `AiProviderException`, and Gemini omits
intermediate thought parts from generated output. See the
[2.2.1 changelog](CHANGELOG.md#221) for tool recovery, diagnostics, and local download fixes.

### Upgrading from 2.1.x

Update the dependencies to `2.2.1`. Applications that use ordinary chat can
continue using `execute` and `stream`. To offer functions in a stored OpenAI
or Gemini chat, use `executeToolStep` and authorize each call before running
it. Custom providers inherit a default implementation that reports
`UNSUPPORTED_OPERATION`. See [Chat and conversation continuation](#chat-and-conversation-continuation).

### Upgrading from 2.0.x

Update both artifacts to `2.2.1` when using the local runtime. Java 17 remains the
minimum version. Existing `execute`, `stream`, and exception constructors remain
available; custom providers inherit defaults for capabilities, cancellation,
lifecycle observation, and response deletion. The default deletion implementation
reports `UNSUPPORTED_OPERATION`.

Handle the new `CHAT` value in exhaustive `AiOperation` switches. `AiResponse`
adds `responseId` as its fifth record component; its four-argument constructor
still works and sets this field to `null`. Review code that reflects over record
components or serializes responses into a fixed schema. Record equality now
includes the continuation ID.

Existing requests still default to `TEXT` and `store(false)`. Chat is an explicit
opt-in and requires permission to store context with the selected provider.
Capability lookup does not grant that permission. Treat unrecognized future
error categories as the generic error path.

## Minimal usage

```java
import java.util.List;

import com.webjetcms.ai.AiClient;
import com.webjetcms.ai.AiProviderConfig;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;
import com.webjetcms.ai.ModelInfo;

try (AiClient client = AiClient.discover()) {
    List<String> providers = client.providers();
    providers.forEach(System.out::println);

    // Let host policy or the user choose a provider with configured credentials.
    String provider = selectConfiguredProvider(providers);
    if (client.hasProvider(provider) == false) {
        throw new IllegalArgumentException("Unknown provider: " + provider);
    }
    AiProviderConfig config = AiProviderConfig.builder(
        secretStore.get(provider + ".apiKey")
    )
        .build();
    List<ModelInfo> models = client.listModels(provider, config);

    // Choose a text-generation model using provider capability information.
    String modelId = selectTextGenerationModel(provider, models);
    if (models.stream().noneMatch(model -> modelId.equals(model.id()))) {
        throw new IllegalArgumentException(
            "Model is not in the provider catalogue: " + modelId
        );
    }

    AiRequest request = AiRequest.builder()
        .model(modelId)
        .instructions("Summarize the supplied text.")
        .inputText(text)
        .store(false)
        .build();

    AiResponse response = client.execute(provider, request, config);
}
```

`AiClient.discover()` creates a client with every provider bundled with WebJET AI.
`client.providers()` returns an immutable `List<String>` sorted by provider ID; it does
not need credentials or make model-catalogue requests. Pass the selected ID to
`listModels`, `execute`, `stream`, or `embed`. The client keeps no hardcoded model list:
`listModels` delegates to the selected provider using the supplied configuration.
The example's `selectConfiguredProvider(...)` and `selectTextGenerationModel(...)`
calls represent host UI or policy. A catalogue entry does not describe model
capabilities, so use provider capability metadata or documentation rather than list
position when selecting a model for an operation.

## Chat and conversation continuation

OpenAI and Gemini support text-only `CHAT` through provider-managed history.
Within an open client, use a configuration for the selected provider and a model
that supports its chat endpoint:

```java
import com.webjetcms.ai.AiOperation;
import com.webjetcms.ai.AiProviders;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;

String providerId = AiProviders.OPENAI; // Or AiProviders.GEMINI
String chatModel = "your-chat-model";
String instructions = "Answer questions about the supplied report.";

AiResponse first = client.execute(providerId, AiRequest.builder()
    .operation(AiOperation.CHAT).model(chatModel)
    .instructions(instructions).inputText("The report says sales doubled.")
    .userPrompt("What changed?").store(true).build(), config);

AiResponse next = client.stream(providerId, AiRequest.builder()
    .operation(AiOperation.CHAT).model(chatModel)
    .instructions(instructions).userPrompt("Summarize that in one sentence.")
    .previousResponseId(first.responseId()).store(true).build(), config, System.out::print);

String continuationId = next.responseId();
```

Send trusted instructions on every turn. Send only the current turn's source text
and question; the provider retrieves earlier context using the supplied ID. Keep
the latest successful `responseId()` with the conversation's provider and account
configuration. IDs are provider-specific and must not be reused across providers
or unrelated conversations. Omit `previousResponseId` to start a new conversation.
The client keeps no conversation history or current ID of its own.

Ordinary chat turns require explicit `store(true)` and non-blank `inputText` or
`userPrompt`; instructions alone are insufficient. Binary input, image options,
translation options, and blank continuation IDs are rejected. `previousResponseId`
is rejected on operations other than `CHAT`. OpenRouter and local providers do not
support `CHAT`; use `TEXT` for independent text requests without stored history.

Successful chat responses include text, usage, `finishReason` equal to `completed`,
and a continuation ID. Tool calls and incomplete responses are rejected. Internal
input blocks echoed by the model are removed by `AiClient`, including during
streaming; response metadata is retained. See the [OpenAI](docs/providers/openai.md#chat)
and [Gemini](docs/providers/gemini.md#chat) guides for protocol details and
[stable error categories](#stable-error-categories) for continuation failures.

For caller-executed functions, use `executeToolStep` with a stored chat request.
Pass the returned call ID with the tool result and the response ID with the next
request. Both [OpenAI Responses](docs/providers/openai.md#native-function-calling)
and [Gemini Interactions](docs/providers/gemini.md#native-function-calling) implement
this non-streaming API.

For on-demand discovery, pass the current permitted catalog, its name accessor,
the initially offered names, and the names from successful loads to
`AiTool.selectOffered`. For a call rejected before execution,
`step.correction(feedback)` returns `AiToolStep.ContinueWithResult` when both
the call ID and the originating response ID are available. If either ID is
missing or blank, it returns `AiToolStep.RepeatRequest`. For a repeat,
submit the same input on its original continuation. Check the
host's budget and cancellation state before sending either request.

### Validating tool arguments

Call `AiToolArgumentValidator.validate(tool, call)` after selecting the offered function
and before executing it. An `InvalidArguments` exception provides correction text
using only fields and constraints from the registered schema. For already decoded JSON,
use `validate(schema, arguments)`. Applications still authorize the operation.

The validator supports `type` (including nullable unions), `enum`, `minimum`,
`properties`, `required`, `additionalProperties`, `patternProperties`, `items`,
`oneOf`, `anyOf`, boolean subschemas and local references to entries in `$defs`.
It accepts the `description` and `default` annotations. Unsupported schema keywords
raise `IllegalArgumentException`. Validation is opt-in for applications using this subset.
Local references use URI fragment and JSON Pointer escaping. Recursive definitions may
refer back to themselves through child properties or array items. A reference cycle
that evaluates the same argument is a schema error. Arguments may be nested up to 80
levels below the root. Beyond that limit, `validate` throws `InvalidArguments` and
`matches` returns `false`.

### Tools with text-only models

Include `AiTextToolProtocol.instructions()` and the descriptions of the functions
you offer in the request instructions. Pass the complete response to
`AiTextToolProtocol.parse(text, maxChars)`. An `Answer` contains the final text,
a `Call` contains the proposed name and a deeply immutable snapshot of its decoded arguments, and an `Invalid`
contains correction feedback. Check the offered name, validate the arguments and
authorize the call before dispatch. The application supplies the result as untrusted
input on the next request and controls the maximum number of attempts. Use this
parser only for turns where you supplied these text-protocol instructions.

## Response lifecycle and failed attempts

Since `2.1.0`, generation calls expose optional response-ID observation independently
of streamed text. OpenAI Responses and Gemini Interactions report IDs as soon as
their adapters read them, including before completion validation:

```java
import java.util.ArrayList;
import java.util.List;
import com.webjetcms.ai.AiCancellationToken;
import com.webjetcms.ai.AiProviderException;
import com.webjetcms.ai.AiRequestLifecycle;

List<String> observedIds = new ArrayList<>();
AiCancellationToken token = new AiCancellationToken();
try {
    AiResponse response = client.stream(
        providerId, request, config, System.out::print, token, observedIds::add
    );
    String successfulContinuationId = response.responseId();
    // The host may now advance its successful continuation.
} catch (AiProviderException failure) {
    AiRequestLifecycle lifecycle = failure.lifecycle();
    String cleanupResponseId = lifecycle.responseId();
    // Retain cleanup information and keep the previous successful continuation.
}
```

The same observer can be passed to `execute(providerId, request, config, token, observer)`.
Single-provider overloads omit `providerId`. Existing methods remain available and
also retain lifecycle metadata on failures; use `AiLifecycleListener.none()` when
calling a new overload without an observer. `AiStreamListener` remains a functional
interface receiving text only.

The observer runs synchronously on the executing thread, once for each call's ID.
It may run after cancellation was requested so cleanup information is not lost.
If it throws, the call fails and retains the observed ID. Non-streaming APIs can
observe IDs only after reading the response body. Legacy providers report IDs
from returned responses or lifecycle metadata retained on failures, including
cancellation after a response was returned. IDs recovered from failures may
already be redacted. If that notification throws, its failure is retained as a
suppressed exception on the original provider failure.

`failure.lifecycle().state()` describes facts independently of `retryable()`:

| State | Meaning |
| --- | --- |
| `NOT_SUBMITTED` | Validation or cancellation stopped the call before submission. |
| `REJECTED` | A recognized provider error explicitly rejected the request. |
| `UNKNOWN` | Submission may have occurred, but no response ID or confirmed rejection is available. |
| `RESPONSE_OBSERVED` | A response ID was observed, even if generation later failed or was cancelled. `responseId()` is null if credential redaction removed the entire ID. |

An ID alone does not establish successful completion, storage, or retrievability.
Only a successfully returned `AiResponse` is eligible for conversation continuation.
Connection failures, ambiguous errors, and uninstrumented provider failures remain
unknown; HTTP status alone is not treated as proof of rejection. The library does
not retry, persist observations, or choose a continuation for the application.

## Deleting stored responses

Since `2.1.0`, OpenAI and Gemini support deletion of one provider-managed response by ID:

```java
import com.webjetcms.ai.AiCancellationToken;
import com.webjetcms.ai.AiResponseDeletion;

AiResponseDeletion deletion = client.deleteResponse(
    providerId, responseId, config, new AiCancellationToken()
);
```

Use the same provider, account, and endpoint that created the response. No model
or generation request is required. The cancellation token is optional, and
clients containing one provider also offer `deleteResponse(responseId, config)`.

The result is `DELETED` when the provider confirms deletion, or `ALREADY_ABSENT`
when it explicitly identifies the requested resource as missing. Unsupported
providers throw `AiProviderException` with category `UNSUPPORTED_OPERATION`.
Other failures, including generic HTTP 404s and unconfirmed success responses,
also throw; they must not be treated as confirmed cleanup. A timeout or
cancellation can occur after remote deletion. The library never retries the
operation automatically or deletes related responses or local history.

`client.capabilities(providerId, model).responseDeletionSupport()` describes
adapter support independently of the selected model: OpenAI and Gemini report
`SUPPORTED`, OpenRouter and local providers report `UNSUPPORTED`, and existing
custom providers default to `UNKNOWN`. Metadata does not establish account access
or compatibility with a custom endpoint.

`AiCapabilities` now includes a fourth record component, `responseDeletionSupport`.
The existing three-argument constructor remains available and sets it to `UNKNOWN`.
Consumers reflecting over record components or using fixed serialization schemas
should account for the additional field; record equality includes it.

The host remains responsible for authorization, choosing which IDs belong to a
conversation, retaining unresolved cleanup work, and removing its local history.
Provider-specific confirmation rules are documented in the
[OpenAI](docs/providers/openai.md#response-deletion) and
[Gemini](docs/providers/gemini.md#response-deletion) guides.

## Image capability lookup

Image rendering controls are model- and operation-specific. Query them before
building a form or request; the lookup uses a release-time static catalogue and
therefore needs neither credentials nor network access:

```java
import java.util.Map;

import com.webjetcms.ai.AiOperation;
import com.webjetcms.ai.AiProviders;
import com.webjetcms.ai.image.ImageOptionDefinition;
import com.webjetcms.ai.image.ImageOptions;

String imageProvider = AiProviders.OPENAI;
String imageModel = "gpt-image-2";
Map<String, ImageOptionDefinition> supported = client.imageOptions(
    imageProvider,
    imageModel,
    AiOperation.GENERATE_IMAGE
);

ImageOptions options = ImageOptions.builder()
    .count(1)
    .size("1024x1024")
    .quality("high")
    .providerOption("background", "transparent")
    .providerOption("output_format", "webp")
    .build();
```

The returned map is immutable and deterministically ordered. Each definition is
a choice list, inclusive integer range, boolean, or patterned string, allowing a
host to render suitable controls. The portable keys are `count`, `size`, and
`quality`; other keys retain the provider's documented wire name. The existing
`new ImageOptions(count, size, quality)` constructor remains available.

Only `GENERATE_IMAGE` and `EDIT_IMAGE` may be queried. An empty map means that
the model is not in this release's static image catalogue. Such model IDs remain
usable without explicit options. For compatibility with custom OpenAI-compatible
endpoints, uncatalogued OpenAI model IDs also retain pass-through support for the
portable `count`, `size`, and `quality` fields; provider-specific options still
require catalogue metadata. Options advertised by a catalogue are validated
locally before transport.

Built-in IDs are also available as the public `String` constants
`AiProviders.OPENAI`, `AiProviders.GEMINI`, and `AiProviders.OPENROUTER`.
`AiProviders.builtIns()` returns the complete immutable, sorted built-in ID list without
creating a client or provider transport. In contrast, `client.providers()` describes
that client and therefore also includes custom providers supplied to `discover(...)`.
A provider added in a newer WebJET AI version appears automatically after the dependency
is updated. Credentials are required only when the application calls that provider.

```java
import java.util.List;

import com.webjetcms.ai.AiProviders;

List<String> bundledProviders = AiProviders.builtIns();
String openAi = AiProviders.OPENAI;
```

### Provider and model capabilities

Query locally known capabilities without credentials or network requests. Use
`client.capabilities(model)` when the client contains only one provider.

```java
import com.webjetcms.ai.AiCapabilities;
import com.webjetcms.ai.AiCapabilities.Continuation;
import com.webjetcms.ai.AiCapabilities.Support;
import com.webjetcms.ai.AiOperation;

AiCapabilities capabilities = client.capabilities(providerId, model);
AiCapabilities.Operation chat = capabilities.operation(AiOperation.CHAT);
boolean canOfferChat = chat.adapterSupport() == Support.SUPPORTED
    && chat.modelSupport() != Support.UNSUPPORTED;
boolean canOfferStreaming = canOfferChat && chat.adapterStreaming() == Support.SUPPORTED;
boolean requiresStorage = chat.continuation() == Continuation.PROVIDER_STORAGE_REQUIRED;
```

`adapterSupport()` describes what the library adapter implements. `modelSupport()`
describes what its metadata knows about the selected model; `UNKNOWN` is not a
rejection. `support()` combines both: either unsupported value yields
`UNSUPPORTED`, two supported values yield `SUPPORTED`, and all other combinations
yield `UNKNOWN`. Thus an uncatalogued text model can still be offered by CMS even
when combined support is unknown. The returned operation map and values are
immutable, with operations ordered by `AiOperation`.

`adapterStreaming()` describes the adapter's streaming path for that operation.
It does not guarantee that the selected model accepts streaming. Listeners receive
text fragments; image media is returned in the completed response where supported.
Embeddings have separate `embeddingSupport()` and `embeddingModelSupport()` values
because they use `EmbeddingRequest` and `embed(...)`, rather than `AiOperation`.

OpenAI and Gemini describe `CHAT` continuation as `PROVIDER_STORAGE_REQUIRED`.
CMS must still explicitly permit storage before setting `store(true)`; lookup
never changes the request or grants storage consent. OpenRouter and current local
providers report `CHAT` as unsupported. Other operations report no continuation.

Remote text/chat and embedding model support remains `UNKNOWN`; model names and
prefixes are not guessed. Known image capabilities reuse the existing static
catalogues and adapter restrictions. OpenRouter's image-generation catalogue does
not establish editing support, so editing remains unknown except for explicitly
excluded models. Local providers recognize the aliases of their loaded model and
reject other model IDs in their metadata, without loading or running another model.

Metadata is advisory and does not verify model availability, account access, or
custom endpoint behavior. Execution retains its existing validation and permits
unknown remote models. Custom providers inherit unknown metadata until they
override `capabilities(model)`; `ModelInfo` and existing APIs remain unchanged.

Add an application-owned provider directly during discovery:

```java
MyProvider custom = new MyProvider(sharedHttpClient, applicationMetrics);
try (AiClient client = AiClient.discover(
    custom
)) {
    // Bundled provider IDs plus MyProvider.PROVIDER_ID are available here.
}
```

The `AiProvider...` parameter lets Java verify that every custom implementation
implements `AiProvider`. Its exact `provider.id()` value appears in
`client.providers()` and selects its operations. Registration is local to that client:
there is no global mutable catalogue or class-path scan. Provider IDs are matched exactly
and case-sensitively and are never trimmed or normalized; duplicate IDs fail discovery.
Pass a fresh custom provider instance to each client. After successful discovery the client
owns and closes all its providers.
If discovery fails, the library closes bundled instances it created, while the caller
retains ownership of supplied custom instances and must close them. Keep each custom
instance in a variable, as above, so failure handling can still access it.

See [Implementing and using a custom AI provider](docs/custom-providers.md)
for a complete implementation, configuration, lifecycle, and usage guide.

Use `AiClient.of(...)` when a host wants only explicitly supplied providers and not
the bundled set:

```java
MyProvider customOnly = new MyProvider();
try (AiClient client = AiClient.of(customOnly)) {
    // Only MyProvider is registered.
}
```

As with `discover(...)`, ownership of the supplied provider transfers to the client only
when `of(...)` returns successfully. If validation fails, the caller retains ownership.

When `AiClient` contains one provider, `execute`, `stream`, `embed`, and `listModels`
select it automatically. Use their provider-ID overloads when the client contains
multiple providers. Identifier-free calls fail clearly if the client contains zero or
multiple providers.

Embeddings use a dedicated request and response API rather than an
`AiOperation` value or `AiResponse`:

```java
import java.util.List;

import com.webjetcms.ai.EmbeddingOptions;
import com.webjetcms.ai.EmbeddingRequest;
import com.webjetcms.ai.EmbeddingResponse;
import com.webjetcms.ai.EmbeddingVector;

EmbeddingResponse embeddingResponse = client.embed(
    provider,
    EmbeddingRequest.builder()
        .model("your-embedding-model")
        .inputs(List.of("First text", "Second text"))
        .options(new EmbeddingOptions(768))
        .build(),
    config
);
List<EmbeddingVector> vectors = embeddingResponse.embeddings();
```

Omit `.options(...)` from the builder to keep the provider model's default
vector width.

Embedding inputs are sent unchanged. `AiClient` does not apply
`PromptInjectionDefense` to `EmbeddingRequest` because adding protection markers
would make those markers part of the embedded content and change the resulting
vectors. Apply any host-specific privacy or content policy before calling
`embed`. `EmbeddingRequest.toString()` reports only the model, input count, and
options, never the input text.

## Preparing local models

The published `webjet-ai-local` JAR also contains a JDK-only preparation tool for the
approved E5 embedding, M2M100 translation, and EuroLLM generation models. The tool
downloads a pinned, verified set of model and tokenizer files and writes one
reproducible ZIP for later use. It does not load or execute the model; runtime ZIP
consumption is a separate integration concern.

When using a source or composite build, no JAR is required. If the consuming
project has `includeBuild('../webjet-ai')`, run the included build's task from the
consuming project:

```shell
./gradlew :webjet-ai:webjet-ai-local:localModelTool \
  --args='prepare --model multilingual-e5-base --output /path/to/multilingual-e5-base-fp32.zip'
```

The task compiles the required classes and uses the same catalogue and command-line
options as the packaged JAR. From the `webjet-ai` checkout itself, omit the included
build prefix and run `./gradlew :webjet-ai-local:localModelTool --args='...'`.

Prepare the portable FP32 bundle:

```shell
java -jar webjet-ai-local-2.2.1.jar prepare \
  --model multilingual-e5-base \
  --output /path/to/multilingual-e5-base-fp32.zip
```

The canonical model ID `intfloat/multilingual-e5-base` is accepted as an alias.
If `--output` is omitted, the tool writes
`multilingual-e5-base-fp32.zip` in the current directory. Existing files are kept
unless `--overwrite` is specified.

Use the same command for the smaller 384-value model:

```shell
java -jar webjet-ai-local-2.2.1.jar prepare \
  --model multilingual-e5-small
```

Its default FP32 output is `multilingual-e5-small-fp32.zip`; the canonical
`intfloat/multilingual-e5-small` ID is also accepted.

An explicitly selected quantized bundle is available for CPUs with AVX-512 VNNI:

```shell
java -jar webjet-ai-local-2.2.1.jar prepare \
  --model multilingual-e5-base \
  --variant int8-avx512-vnni
```

Its default output is `multilingual-e5-base-int8-avx512-vnni.zip`. FP32 is the
portable default; select INT8 only when the target server supports AVX-512 VNNI.

The generated ZIP contains these root-level entries in a stable order:

```text
webjet-model.json
model.onnx
config.json
tokenizer.json
tokenizer_config.json
special_tokens_map.json
sentencepiece.bpe.model
MODEL_CARD.md
SHA256SUMS
```

Every upstream file is pinned to a full Hugging Face revision and accepted only
after its byte size and SHA-256 match the built-in recipe. `SHA256SUMS` records
the packaged contents. Downloads and ZIP creation use temporary files, so a failed
run does not expose a partial destination.

The embedding width is fixed at 768 for E5 base and 384 for E5 small.
`--dimensions` can be used as a configuration check; a value that does not match
the selected model is rejected before a download starts. Preparation progress is
written to standard error, while a successful run writes only the absolute ZIP
path to standard output. Use `--help` for all options and `--version` to print the
JAR version.

Prepare the portable quantized M2M100 translation bundle in the same way:

```shell
java -jar webjet-ai-local-2.2.1.jar prepare \
  --model facebook/m2m100_418M \
  --variant int8
```

Its default output is `m2m100-418m-int8.zip`. M2M100 also accepts `--variant fp32`,
but INT8 is the portable default because the two FP32 graphs require substantially
more memory and disk space. Both variants are pinned to one approved
`Xenova/m2m100_418M` ONNX conversion revision. The text bundle includes separate
encoder and merged-decoder graphs plus all tokenizer assets; language tokens are
read from that tokenizer rather than hardcoded by the library.

Prepare EuroLLM-1.7B-Instruct for local multilingual text generation:

```shell
java -jar webjet-ai-local-2.2.1.jar prepare \
  --model utter-project/EuroLLM-1.7B-Instruct
```

The alias `eurollm-1.7b-instruct` is also accepted. Its only approved variant is
the portable `q4-k-m` GGUF quantization and its default output is
`eurollm-1.7b-instruct-q4-k-m.zip`. The bundle contains the approximately 1.05 GB
model, its model card, a schema-v1 manifest, and checksums from the pinned
`QuantFactory/EuroLLM-1.7B-Instruct-GGUF` conversion. Tokenizer data is embedded
in the GGUF model.

`webjet-ai-local-model-tool` only prepares local model bundles and can run from the
`webjet-ai-local` JAR with only a JDK. Model execution through the same artifact
requires its runtime dependencies. Ordinary cloud-provider users only need
`webjet-ai` and do not receive ONNX Runtime, llama.cpp, or tokenizer native dependencies.

Portable model ZIPs can be prepared on one operating system and used on another
supported platform without downloading or rebuilding them. Windows x64 uses the
native libraries already included in the runtime dependencies and requires a
64-bit x86 Java 17 or newer JVM. Intel macOS and Windows ARM64 are not supported.

## Running a local embedding model

Add the runtime artifact through Maven or Gradle so its pinned native dependency
graph is resolved. Copying only `webjet-ai-local.jar` is not sufficient.

```gradle
dependencies {
    implementation 'com.webjetcms:webjet-ai-local:2.2.1'
}
```

Open the ZIP once, reuse the provider, and close it during application shutdown:

```java
import java.nio.file.Path;
import java.util.List;

import com.webjetcms.ai.EmbeddingInputType;
import com.webjetcms.ai.EmbeddingOptions;
import com.webjetcms.ai.EmbeddingRequest;
import com.webjetcms.ai.EmbeddingResponse;
import com.webjetcms.ai.provider.local.LocalEmbeddingModelProvider;

try (LocalEmbeddingModelProvider provider = LocalEmbeddingModelProvider.open(
    Path.of("/models/multilingual-e5-small-fp32.zip")
)) {
    EmbeddingResponse documents = provider.embed(new EmbeddingRequest(
        null,
        List.of("Bratislava is the capital of Slovakia."),
        new EmbeddingOptions(null, EmbeddingInputType.DOCUMENT)
    ));
    EmbeddingResponse queries = provider.embed(new EmbeddingRequest(
        null,
        List.of("What is the capital of Slovakia?"),
        new EmbeddingOptions(null, EmbeddingInputType.QUERY)
    ));
}
```

The provider applies the approved model's input preparation before tokenization;
applications must not add model-specific prefixes themselves. Use `DOCUMENT` for
passages being indexed and `QUERY` for search text. The default is `DOCUMENT`,
which preserves the behavior of the one-argument and no-argument
`EmbeddingOptions` constructors. Inputs are truncated to the bundle limit of 512
tokens, batched eight at a time by default, mean-pooled with the attention mask,
and L2-normalized to 768 values for E5 base or 384 for E5 small.

The provider can also be owned by an explicitly configured client:

```java
try (AiClient client = AiClient.of(LocalEmbeddingModelProvider.open(modelZip))) {
    EmbeddingResponse response = client.embed(
        request,
        AiProviderConfig.empty()
    );
}
```

`AiClient.discover()` does not create a local provider because the ZIP path and
lifecycle must be explicit. Advanced initialization supports `intraOpThreads`,
`maximumBatchSize`, and an existing writable temporary-directory parent through
`LocalEmbeddingModelProvider.builder(path)`.

FP32 bundles are supported on Linux x86-64, Windows x64, and macOS ARM64. The INT8 variant is
accepted only on Linux x86-64 when `/proc/cpuinfo` proves AVX-512 VNNI support;
there is no automatic fallback. Opening a provider temporarily requires enough
free disk space to extract the model in addition to the original ZIP: about 1.11
GB for E5 base FP32 or 470 MB for E5 small FP32. Normal `close()` removes the
private extracted directory; abrupt JVM termination can leave it for
operating-system or administrator cleanup.

The runtime uses only files from the validated ZIP. Initialization forces DJL's
JVM-wide `ai.djl.offline=true` policy and disables ONNX Runtime telemetry. It never
downloads a model or tokenizer and accepts no model URL.

## Running local translation

Both FP32 and INT8 M2M100 bundles are supported on Linux x86-64, Windows x64,
and macOS ARM64. Unlike the E5 INT8 variant, M2M100 INT8 does not require AVX-512 VNNI.

M2M100 uses the normal `TEXT` request and text-only response. Supply the text
literally through `inputText` and the language pair through `TranslationOptions`:

```java
import java.nio.file.Path;

import com.webjetcms.ai.AiClient;
import com.webjetcms.ai.AiProviderConfig;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;
import com.webjetcms.ai.TranslationOptions;
import com.webjetcms.ai.provider.local.LocalTranslationModelProvider;

try (AiClient client = AiClient.of(LocalTranslationModelProvider.open(
    Path.of("/models/m2m100-418m-int8.zip")
))) {
    AiRequest request = AiRequest.builder()
        .model("facebook/m2m100_418M")
        .inputText("Hello, how are you?")
        .translationOptions(new TranslationOptions("en", "sk", 100))
        .build();

    AiResponse response = client.execute(request, AiProviderConfig.empty());
    String translated = response.text();
}
```

This model is a deterministic text transformer, not an instruction-following
language model. Do not set `instructions` or `userPrompt`; those fields are rejected.
The provider deliberately tells `AiClient` to preserve the `inputText` value
unchanged instead of adding prompt-security boundary text. Other providers retain
the default protected-prompt behavior.

Language selection may instead be configured as provider defaults, which makes the
direct convenience call return only a string:

```java
try (LocalTranslationModelProvider provider = LocalTranslationModelProvider.builder(modelZip)
    .sourceLanguage("en")
    .targetLanguage("sk")
    .build()) {
    String translated = provider.translate("Hello, how are you?");
}
```

Per-request `TranslationOptions` override builder defaults. `supportedLanguages()` returns
the immutable set discovered from the validated tokenizer. Generation currently uses
deterministic greedy decoding, is capped at 200 output tokens by the approved M2M100
bundle, and does not support streaming. The provider and its ONNX sessions are reusable;
open them once and close them during application shutdown.

## Running local text generation

EuroLLM-1.7B-Instruct uses the normal `TEXT` request. Trusted instructions describe
the task, `inputText` supplies the CMS content, and the result is returned through
`AiResponse.text()`:

```java
import java.nio.file.Path;

import com.webjetcms.ai.AiClient;
import com.webjetcms.ai.AiProviderConfig;
import com.webjetcms.ai.AiRequest;
import com.webjetcms.ai.AiResponse;
import com.webjetcms.ai.provider.local.LocalGenerationModelProvider;

try (AiClient client = AiClient.of(LocalGenerationModelProvider.builder(
    Path.of("/models/eurollm-1.7b-instruct-q4-k-m.zip")
).maximumOutputTokens(80).build())) {
    AiRequest request = AiRequest.builder()
        .model("utter-project/EuroLLM-1.7B-Instruct")
        .instructions("Summarize the input in one sentence.")
        .inputText(articleText)
        .build();

    AiResponse response = client.execute(request, AiProviderConfig.empty());
    String summary = response.text();
}
```

For a simple end-user prompt, the direct convenience method returns only a string:

```java
try (LocalGenerationModelProvider provider = LocalGenerationModelProvider.open(modelZip)) {
    String result = provider.generate("Explain this product description in plain language.");
}
```

The provider can perform multilingual CMS tasks such as summarization, rewriting,
classification, and extraction; behavior is selected by the request text, not by a
separate operation enum. EuroLLM-1.7B-Instruct is a quantized 1.7-billion-parameter
model, so output quality and factual reliability remain below larger hosted language
models. Review generated content before publishing it.

The model has a 4,096-token context. Requests that do not leave room for the configured
output limit are rejected rather than truncated. Generation uses deterministic greedy
decoding, defaults to at most 200 output tokens, and does not support streaming. Calls
on one provider instance are serialized by the native runtime. The Q4_K_M bundle is
accepted on Linux x86-64, Windows x64, and macOS ARM64. The provider retains the default
protected-prompt handling, rejects requests whose immutable `suspiciousSources()`
metadata indicates prompt injection, and rejects reserved chat control tokens. Apply
any additional host content policy before inference.

If generated output contains a library safety marker such as
`[BEGIN_UNTRUSTED_INPUT_TEXT]`, the provider discards the entire completion and throws
a non-retryable `AiProviderException` with category `AiErrorCategory.OUTPUT_REJECTED`.
This also covers closing markers, security/task markers, Markdown-escaped forms of
the tags, and reserved chat control tokens. Empty completions produce the same
category. Both `execute(...)` and `generate(...)` report the failure; neither returns
an empty success. Rejected output is omitted from the exception message, raw response,
and cause.

The provider trims generated text and appends `...` to non-empty answers that do not
end with `.` to indicate a potentially unfinished sentence.

## Provider guides

Each provider guide shows how to build requests for text, chat where supported,
streaming, multimodal input, image generation, image editing, and text embeddings. The capability
tables also identify fields that a particular adapter forwards or ignores.

- [OpenAI](docs/providers/openai.md)
- [Google Gemini](docs/providers/gemini.md)
- [OpenRouter](docs/providers/openrouter.md)
- [Custom providers](docs/custom-providers.md)

## Automatic request preparation

Pass the immutable `AiRequest` directly to `AiClient.execute(...)` or
`AiClient.stream(...)`. The client automatically prepares a protected copy before
delegating to the provider: it hardens trusted instructions and protects untrusted
input text and user prompts. The original request keeps its readable input values.

For `CHAT`, the client also removes echoed `BEGIN_UNTRUSTED_*` input blocks from
completed responses and streamed text, even when a marker spans multiple chunks.
The enclosed source text is omitted together with its markers; the generated
answer and response metadata are retained. Other operations keep their original
response text. This is output cleanup, not a substitute for prompt-injection
defenses. Responses already saved by a host application are not rewritten.
Streaming may buffer marker fragments and leading whitespace; concatenated text
retains the same answer indentation as the completed response.

An `AiProvider` may explicitly select literal handling when boundary markers would
change the result. The local M2M100 provider uses it for deterministic translation.
The local EuroLLM provider retains protected prompt preparation and also rejects
requests already detected as prompt injection. Protected prompt preparation remains
the default for existing and custom generative providers.

Hosts with an audit trail can inspect the immutable `request.suspiciousSources()`
metadata. Ordinary callers do not need to handle request preparation or detection
metadata. Bundled providers also apply the defenses idempotently so direct provider
calls remain protected.

Standard `{inputText}` and `{userPrompt}` instruction placeholders can be expanded
without giving replacement values instruction authority:

```java
AiPromptTemplate.ExpansionResult expanded = AiPromptTemplate.expand(
    "Summarize: {inputText}\nStyle: {userPrompt}",
    sourceText,
    userPrompt
);
```

Expansion is single-pass and repeat-safe: placeholders introduced inside an
untrusted value remain literal, canonical untrusted-data blocks are not scanned
again, and consumed or suspicious fields are reported to the host.

## Cancelling a request

Create one `AiCancellationToken` per call and pass it to the `execute` or `stream`
overload. Both remain synchronous; the host owns its executor and task registry.
The overloads are also available with an explicit provider ID.

```java
AiCancellationToken cancellation = new AiCancellationToken();
Future<AiResponse> future = executor.submit(
    () -> client.execute(request, config, cancellation)
);

// In the Stop, New chat, or editor-close handler for this task:
cancellation.cancel(); // Abort the AI request through its provider
future.cancel(true);   // Cancel the task and request thread interruption
```

For streaming, pass the token after the listener:

```java
AiResponse response = client.stream(request, config, listener, cancellation);
```

Use `com.webjetcms.ai.AiCancellationToken` and `java.util.concurrent.Future` in the
first example. Create the token before submitting the task so Stop can also cancel
work that has not started yet. The token is thread-safe and cannot be reset;
repeated `cancel()` calls are harmless. Sharing a token intentionally cancels all
calls using it, so use a fresh token for every independent task.

OpenAI, Gemini, and OpenRouter abort the individual HTTP request, including blocked
reads and streaming responses. Text, chat, and image requests use the same mechanism
where supported by the adapter. Other concurrent calls and the shared client remain
usable. Cancellation does not close the provider, create threads, or change storage
consent. `embed` and `listModels` retain their existing APIs without token overloads.

When observed before the final result check, cancellation throws
`AiProviderException` with `category() == AiErrorCategory.CANCELLED` and
`retryable() == false`, including after credential redaction. A cancelled call does
not return a successful partial response. Existing exception constructors default
to `AiErrorCategory.UNKNOWN`; ordinary timeouts are not classified as cancellation.
If the host also cancels its `Future`, `Future.get()` reports Java's
`CancellationException` instead of exposing the worker's provider exception.

Cancellation after the final check cannot retract a successful result. An already
dispatched listener callback may finish, so the host must discard stale callbacks
and results when a chat or editor has changed. Aborting HTTP cannot guarantee that
the remote provider stops generation, avoids charges, or deletes stored context.

Existing custom and local providers remain compatible through default methods that
check cancellation before and after blocking execution and around listener calls.
These defaults cannot interrupt blocked transport or native inference; a provider
must override the token overloads to implement active cancellation. Existing
token-free methods retain their signatures and behavior.

## Stable error categories

Use `AiProviderException.category()` for recovery decisions, together with
`statusCode()` and `retryable()`. Message text remains diagnostic and is not a
stable API.

| Category | Meaning |
| --- | --- |
| `CANCELLED` | Explicit caller cancellation; never automatically retry. |
| `INVALID_CONTINUATION` | A supplied chat continuation ID is blank or a structured provider error identifies it as unusable. The host can offer to start a new conversation. |
| `UNSUPPORTED_OPERATION` | A known provider adapter or model limitation, including unsupported streaming or embeddings. The host can offer a supported operation or provider. |
| `OUTPUT_REJECTED` | Local generation discarded unsafe or empty output. No generated text is returned; the failure is non-retryable. |
| `UNKNOWN` | No reliable specific classification; use the existing status and retryability information. |

OpenAI classifies continuation failures only for a continuing `CHAT` request and
an explicit error code or parameter identifying `previous_response_id`. This
applies to HTTP errors, failed response payloads, and SSE error events. Arbitrary
model output, message text, and generic HTTP 400/404 responses are not used for
classification. Gemini's documented error schema currently provides no reliable
continuation-specific discriminator, so its remote continuation failures remain
`UNKNOWN`.

Existing constructors still default to `UNKNOWN`. Custom adapters can use the
categorized constructor or `exception.withCategory(category)`, which preserves
the original diagnostics. Credential redaction preserves all categories. Missing
storage consent and unrelated input validation remain `UNKNOWN`; the library
does not reset conversations, retry requests, or enable storage in response to
these categories.

Hosts can expose `category().name()`, `statusCode()`, and `retryable()` in their
error DTOs while keeping `rawResponse()` and exception causes out of frontend
responses. Treat unknown future category names as the generic recovery path.

## Media and response values

Additional immutable value helpers include `BinaryContent.from(path, mediaType)`,
`GeneratedMedia.isImage()` and `suggestedFileExtension()`, `TokenUsage.plus(...)`,
`AiResponse.withText(...)`, and `ModelInfo.displayLabel()`.

## Host-supplied configuration

The host application owns credentials and runtime settings. Resolve them
immediately before a provider call and pass an immutable `AiProviderConfig`:

```java
AiProviderConfig config = AiProviderConfig.builder(secretStore.get("openai.apiKey"))
    .connectTimeout(Duration.ofSeconds(10))
    .responseTimeout(Duration.ofMinutes(2))
    .build();
```

This design lets applications rotate credentials and change endpoints or
timeouts without rebuilding the library. Custom production endpoints must use
HTTPS. Loopback HTTP can be enabled explicitly for local integration tests.

Credentials must never be logged, serialized, or used directly in cache keys.
`AiProviderConfig.toString()` redacts its API key, and provider exceptions redact
the configured API key and trusted-header values. `AiRequest` denies provider
storage by default; applications must opt in explicitly with `store(true)`.

WebJET CMS maps its own runtime constants and request metadata in a CMS-owned
configuration service. Other applications should provide an equivalent adapter
for their configuration system; the library itself does not read host-specific
settings.

## Build and test

```shell
./gradlew clean check javadoc
```

The `checkStandaloneBoundary` verification rejects imports from WebJET CMS,
Spring, servlet APIs, and JPA. Build outputs include the main, sources, and
Javadoc JARs.

Both modules default to `2.2.1`. The release workflow supplies the version from
the signed tag. The following command runs the same release checks locally.

```shell
./gradlew clean check javadoc -PreleaseVersion=2.2.1
```

For simultaneous local development with a consuming Gradle project, use a
composite build instead of publishing to `mavenLocal()`:

```shell
./gradlew --include-build ../webjet-ai test
```

To test the `2.2.1` release candidate through a normal Maven dependency graph
instead:

```shell
./gradlew -PreleaseVersion=2.2.1 publishToMavenLocal
```

Then add `mavenLocal()` and depend on
`com.webjetcms:webjet-ai-local:2.2.1` in the consuming project.

The opt-in production-bundle smoke test performs no download:

```shell
./gradlew :webjet-ai-local:localModelSmokeTest \
  -PlocalModelBundle=/path/multilingual-e5-base-fp32.zip
```

The generation regression uses a production EuroLLM Q4_K_M bundle in a fresh test
JVM. It checks task following through the provider and `AiClient`, injection
rejection, and explicit failure when the real model echoes an internal marker:

```shell
./gradlew --no-daemon :webjet-ai-local:localGenerationModelSmokeTest \
  -PlocalModelBundle=/path/eurollm-1.7b-instruct-q4-k-m.zip
```

This task performs no download and runs even if a previous invocation passed.
It opens the native model once per test JVM; it does not reload a web application
or test native-library reinitialization across application class loaders.

## Releases

Releases follow semantic versioning and are published to Maven Central from a
protected GitHub environment. A maintainer creates a `vX.Y.Z` tag on `main`;
the tag must be annotated and cryptographically verified by GitHub. After
approval, CI builds a signed Maven bundle, waits for Central validation,
and automatically creates the GitHub Release. The deployment uses
`publishingType=USER_MANAGED` and waits for you to click **Publish** in
[Central Portal](https://central.sonatype.com/publishing). Snapshot artifacts
are not published.

Local release builds accept either an ASCII-armored private key in the
`signingKey` Gradle property or a local GPG key selection via
`signingKeyId=0x...` or `signing.gnupg.keyName=0x...`. When a key ID is used,
the build switches to `gpg` and reads the secret key from the local GPG
keyring, matching traditional Maven `gpg:sign-and-deploy-file` usage. Keep
these properties in `~/.gradle/gradle.properties` or CI secrets, for example:

```properties
releaseVersion=2.2.1
signingKeyId=0x36F2327F
```

If you sign with an in-memory exported private key instead, also provide
`signingPassword`. To create the Central bundle locally, run:

```shell
./gradlew centralBundle -PreleaseVersion=2.2.1 -PsigningKeyId=0x36F2327F
```

During a local interactive run, Gradle prints the resolved `releaseVersion` and
waits for Enter before the release flow continues. In CI or other non-interactive
environments, the confirmation step logs the version and continues automatically.

GitHub Packages deployments use the same signed `mavenJava` publication and accept
both stable and `-SNAPSHOT` semantic versions. Configure `githubUsername` and
`githubToken` in `~/.gradle/gradle.properties` or export `GITHUB_USERNAME` and
`GITHUB_TOKEN`, then run:

```shell
./gradlew publishAllPublicationsToGitHubPackagesRepository -PreleaseVersion=2.2.1-SNAPSHOT
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development rules,
[SECURITY.md](SECURITY.md) for responsible vulnerability reporting, and
[PROVENANCE.md](PROVENANCE.md) for the extraction history.

## License

Copyright 2026 InterWay, a. s.

Licensed under the [Apache License 2.0](LICENSE).
