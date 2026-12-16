package com.webjetcms.ai;

import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.function.Function;

import com.webjetcms.ai.internal.ToolJson;

/**
 * Caller-selected function offered to a model.
 * @param name function identifier
 * @param description instructions for selecting the function
 * @param inputSchema JSON object describing the arguments
 */
public record AiTool(String name, String description, String inputSchema) {
    /**
     * Validates the name and schema.
     * @param name function identifier
     * @param description instructions for selecting the function
     * @param inputSchema JSON object describing the arguments
     */
    public AiTool {
        if (name == null || !name.matches("[A-Za-z0-9_-]{1,64}")) throw new IllegalArgumentException("Invalid tool name");
        ToolJson.object(inputSchema);
    }

    /**
     * Selects direct and successfully discovered functions from the caller's current permitted catalog.
     * The catalog order is preserved. Host definitions can be selected before serializing their schemas.
     * @param <T> caller's tool definition type, which may be {@link AiTool}
     * @param permitted catalog authorized for this request
     * @param nameOf extracts a definition's function name
     * @param direct names offered from the beginning of the turn, including discovery functions
     * @param loaded names discovered during the turn
     * @return the matching definitions in catalog order
     */
    public static <T> List<T> selectOffered(List<T> permitted, Function<? super T, String> nameOf,
            Collection<String> direct, Collection<String> loaded) {
        var names = new HashSet<>(direct);
        names.addAll(loaded);
        return permitted.stream().filter(tool -> names.contains(nameOf.apply(tool))).toList();
    }
}
