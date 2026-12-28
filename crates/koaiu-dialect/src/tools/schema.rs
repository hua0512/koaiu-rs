//! Schema-position cleanup for strict provider function declarations.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value};

use crate::{DialectError, Result};

/// Remove null `required` keywords while preserving property names and data
/// carried by `default`, `enum`, `const`, and examples.
pub fn cleanup_required_null(schema: &mut Value) -> bool {
    walk(schema, false, &mut None)
}

/// Clean strict-provider schemas and lower string constants to exact enums.
///
/// # Errors
///
/// Returns [`DialectError::ToolSchema`] for unsupported constants, conflicting
/// constraints, invalid schema nodes, or positional tuple schemas.
pub(crate) fn normalize(schema: &mut Value) -> Result<bool> {
    let mut error = None;
    let changed = walk(schema, true, &mut error);
    match error {
        Some(reason) => Err(DialectError::ToolSchema(reason)),
        None => Ok(changed),
    }
}

/// Normalize a native Anthropic function schema without changing its argument
/// envelope. Root unions require the translated Responses tool bridge.
///
/// # Errors
///
/// Returns [`DialectError::ToolSchema`] when the root is not an object schema
/// or needs argument wrapping that native passthrough cannot restore.
pub(crate) fn normalize_anthropic_native(schema: &mut Value) -> Result<bool> {
    let mut changed = normalize(schema)?;
    let object = schema
        .as_object_mut()
        .expect("normalize checked schema object");
    if ["oneOf", "anyOf", "allOf"]
        .iter()
        .any(|key| object.contains_key(*key))
    {
        return Err(DialectError::ToolSchema(
            "native Anthropic function schemas cannot contain root unions",
        ));
    }
    match object.get("type") {
        Some(Value::String(kind)) if kind == "object" => {}
        None | Some(Value::Null) => {
            object.insert("type".to_owned(), Value::String("object".to_owned()));
            changed = true;
        }
        _ => {
            return Err(DialectError::ToolSchema(
                "Anthropic function schemas must describe object arguments",
            ));
        }
    }
    Ok(changed)
}

/// Keep the first of identical Anthropic tool declarations, preserving its
/// name, position, cache controls and other options.
///
/// # Errors
///
/// Returns [`DialectError::ToolSchema`] when declarations with the same name
/// differ. Names alone cannot disambiguate their tool choice or history.
pub fn deduplicate_anthropic_tools(body: &mut Value) -> Result<bool> {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    if tools.len() < 2 {
        return Ok(false);
    }
    let mut names = HashMap::with_capacity(tools.len());
    let mut keep = Vec::with_capacity(tools.len());
    for tool in tools.iter() {
        let Some(name) = tool.get("name").and_then(Value::as_str) else {
            keep.push(true);
            continue;
        };
        match names.entry(name) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(tool);
                keep.push(true);
            }
            std::collections::hash_map::Entry::Occupied(entry) => {
                if *entry.get() != tool {
                    return Err(DialectError::ToolSchema(
                        "conflicting Anthropic tool declarations",
                    ));
                }
                keep.push(false);
            }
        }
    }
    if keep.iter().all(|keep| *keep) {
        return Ok(false);
    }
    let mut index = 0;
    tools.retain(|_| {
        let retain = keep[index];
        index += 1;
        retain
    });
    Ok(true)
}

/// Deduplicate declarations and normalize native custom Anthropic schemas in
/// an already parsed request. Server tools own their schema contracts.
///
/// # Errors
///
/// Returns [`DialectError::ToolSchema`] for conflicting tool declarations, a
/// custom tool without an input schema, or an input schema that cannot
/// be preserved in the Messages format. Earlier tools may already have
/// been normalized when a later declaration fails.
pub fn normalize_anthropic_tools(body: &mut Value) -> Result<bool> {
    let mut changed = deduplicate_anthropic_tools(body)?;
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    for tool in tools {
        if tool
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind != "custom")
        {
            continue;
        }
        let schema = tool
            .get_mut("input_schema")
            .ok_or(DialectError::ToolSchema(
                "Anthropic custom tool is missing input_schema",
            ))?;
        changed |= normalize_anthropic_native(schema)?;
    }
    Ok(changed)
}

/// Check object closure in Anthropic JSON output schemas without rewriting them.
/// Tool inputs, defaults, examples and unknown output formats remain opaque.
///
/// # Errors
///
/// Returns [`DialectError::OutputSchema`] if the JSON schema is missing, a schema
/// node is malformed, or an object permits unspecified properties. Other
/// provider schema limitations are validated upstream.
pub fn validate_anthropic_output_schema(body: &Value) -> Result<()> {
    let Some(format) = body.pointer("/output_config/format") else {
        return Ok(());
    };
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return Ok(());
    }
    let schema = format.get("schema").ok_or(DialectError::OutputSchema(
        "output_config.format.schema is required",
    ))?;
    validate_output_objects(schema)
}

fn validate_output_objects(schema: &Value) -> Result<()> {
    let object = schema
        .as_object()
        .ok_or(DialectError::OutputSchema("value must be a schema object"))?;
    let object_type = match object.get("type") {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind.as_str() == Some("object")),
        _ => false,
    };
    if (object_type
        || object.contains_key("properties")
        || object.contains_key("additionalProperties"))
        && object.get("additionalProperties") != Some(&Value::Bool(false))
    {
        return Err(DialectError::OutputSchema(
            "additionalProperties must be false for object schemas",
        ));
    }
    for (keyword, child) in object {
        match keyword.as_str() {
            "properties" | "$defs" | "definitions" => {
                let children = child.as_object().ok_or(DialectError::OutputSchema(
                    "schema field must map names to schemas",
                ))?;
                for child in children.values() {
                    validate_output_objects(child)?;
                }
            }
            "items" => validate_output_objects(child)?,
            "anyOf" | "allOf" | "oneOf" => {
                let children = child.as_array().ok_or(DialectError::OutputSchema(
                    "schema field must be an array of schemas",
                ))?;
                for child in children {
                    validate_output_objects(child)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Lower Code Assist declarations when weaker validation is acceptable.
/// Unsupported constraints may disappear. Enforce the original schema
/// before executing any call. On error, discard the partially modified body.
pub fn lower_antigravity_tools_permissive(body: &mut Value) -> Result<bool> {
    lower_antigravity_tools_inner(body, true)
}

/// Convert tool parameters to the supported Code Assist schema subset.
/// Returns [`DialectError::ToolSchema`] for conflicting parameter fields
/// and assertions that would lose their meaning. On error, discard the
/// partially modified body.
pub fn lower_antigravity_tools(body: &mut Value) -> Result<bool> {
    lower_antigravity_tools_inner(body, false)
}

fn lower_antigravity_tools_inner(body: &mut Value, permissive: bool) -> Result<bool> {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    let mut changed = false;
    for tool in tools {
        let Some(declarations) = tool
            .get_mut("functionDeclarations")
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        for declaration in declarations {
            let object = declaration.as_object_mut().ok_or(DialectError::ToolSchema(
                "Code Assist function declaration must be an object",
            ))?;
            if object.contains_key("parametersJsonSchema") && object.contains_key("parameters") {
                return Err(DialectError::ToolSchema(
                    "function parameter schema fields are mutually exclusive",
                ));
            }
            let public_schema = object.contains_key("parametersJsonSchema");
            let Some(mut schema) = object
                .remove("parametersJsonSchema")
                .or_else(|| object.remove("parameters"))
            else {
                continue;
            };
            changed |= if permissive {
                normalize_permissive(&mut schema)?
            } else {
                normalize(&mut schema)?
            };
            changed |= lower_antigravity_schema(&mut schema, true, permissive)?;
            if !object_root(&schema) {
                return Err(DialectError::ToolSchema(
                    "Code Assist function schemas must describe object arguments",
                ));
            }
            object.insert("parameters".to_owned(), schema);
            changed |= public_schema;
        }
    }
    Ok(changed)
}

/// Opt-in permissive schema normalization: lowers non-string `const` into a
/// single-element `enum` and strips positional `prefixItems` tuples rather than
/// failing closed.
pub(crate) fn normalize_permissive(schema: &mut Value) -> Result<bool> {
    let mut error = None;
    let changed = walk_inner(schema, true, true, &mut error);
    if let Some(reason) = error {
        return Err(DialectError::ToolSchema(reason));
    }
    Ok(changed)
}

fn lower_antigravity_schema(schema: &mut Value, root: bool, permissive: bool) -> Result<bool> {
    let object = schema.as_object_mut().ok_or(DialectError::ToolSchema(
        "Code Assist schema nodes must be objects",
    ))?;
    let mut changed = strip_antigravity_metadata_keywords(object);
    changed |= flatten_antigravity_all_of(object, permissive)?;
    if permissive {
        changed |= strip_permissive_antigravity_keywords(object);
    }
    for (keyword, value) in object.iter_mut() {
        match keyword.as_str() {
            "properties" => {
                let Some(properties) = value.as_object_mut() else {
                    return Err(DialectError::ToolSchema(
                        "properties must map names to schemas",
                    ));
                };
                for child in properties.values_mut() {
                    changed |= lower_antigravity_schema(child, false, permissive)?;
                }
            }
            "items" => {
                changed |= lower_antigravity_schema(value, false, permissive)?;
            }
            "type" | "description" | "required" | "enum" | "title" => {}
            _ => {
                return Err(DialectError::ToolSchema(
                    "Code Assist parameters contain an unsupported keyword",
                ));
            }
        }
    }
    match object.get("type").and_then(Value::as_str) {
        Some("object" | "string" | "number" | "integer" | "boolean") => {}
        Some("array") if object.get("items").is_some_and(Value::is_object) => {}
        None if !object.contains_key("type") => {
            let inferred = if object
                .get("enum")
                .and_then(Value::as_array)
                .is_some_and(|values| !values.is_empty() && values.iter().all(Value::is_string))
            {
                "string"
            } else if root {
                "object"
            } else {
                return Err(DialectError::ToolSchema(
                    "Code Assist schema requires an expressible type",
                ));
            };
            object.insert("type".to_owned(), Value::String(inferred.to_owned()));
            changed = true;
        }
        _ => {
            return Err(DialectError::ToolSchema(
                "Code Assist schema type or array items cannot be preserved",
            ));
        }
    }
    if object.get("enum").is_some_and(|values| {
        values
            .as_array()
            .is_none_or(|values| values.iter().any(|value| !value.is_string()))
    }) || (object.contains_key("enum")
        && object.get("type").and_then(Value::as_str) != Some("string"))
    {
        return Err(DialectError::ToolSchema(
            "Code Assist enum requires a string schema with string values",
        ));
    }
    Ok(changed)
}

fn is_antigravity_expressible_keyword(keyword: &str) -> bool {
    matches!(
        keyword,
        "properties" | "items" | "type" | "description" | "required" | "enum" | "title"
    )
}

fn strip_antigravity_metadata_keywords(object: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    for keyword in [
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "deprecated",
        "examples",
    ] {
        changed |= object.remove(keyword).is_some();
    }
    if object.get("additionalProperties") == Some(&Value::Bool(true)) {
        object.remove("additionalProperties");
        changed = true;
    }
    changed
}

fn strip_permissive_antigravity_keywords(object: &mut Map<String, Value>) -> bool {
    let strip_keys: Vec<String> = object
        .keys()
        .filter(|keyword| !is_antigravity_expressible_keyword(keyword))
        .cloned()
        .collect();
    let changed = !strip_keys.is_empty();
    for key in strip_keys {
        object.remove(&key);
    }
    changed
}

fn flatten_antigravity_all_of(object: &mut Map<String, Value>, permissive: bool) -> Result<bool> {
    let Some(all_of) = object.remove("allOf") else {
        return Ok(false);
    };
    let Value::Array(branches) = all_of else {
        if permissive {
            return Ok(true);
        }
        return Err(DialectError::ToolSchema(
            "Code Assist allOf must be an array of schemas",
        ));
    };
    if !permissive && branches.is_empty() {
        return Err(DialectError::ToolSchema(
            "Code Assist allOf must contain schemas",
        ));
    }

    if object.get("required").is_some_and(Value::is_null) {
        object.remove("required");
    }
    let mut merged_required = Vec::new();
    let mut seen_required = BTreeSet::new();
    let has_parent_required = if let Some(required) = object.get("required") {
        let names = required.as_array().ok_or(DialectError::ToolSchema(
            "required must be an array of property names",
        ))?;
        for item in names {
            let Some(name) = item.as_str() else {
                if permissive {
                    continue;
                }
                return Err(DialectError::ToolSchema(
                    "required must be an array of property names",
                ));
            };
            if seen_required.insert(name.to_owned()) {
                merged_required.push(name.to_owned());
            }
        }
        true
    } else {
        false
    };

    let mut added_required = BTreeSet::new();
    let mut saw_object_branch = object.contains_key("properties") || has_parent_required;
    let mut saw_array_branch = object.get("items").is_some_and(|v| !v.is_null());

    for mut branch in branches {
        let Some(branch_obj) = branch.as_object_mut() else {
            if permissive {
                continue;
            }
            return Err(DialectError::ToolSchema(
                "Code Assist allOf branches must be schema objects",
            ));
        };
        strip_antigravity_metadata_keywords(branch_obj);
        flatten_antigravity_all_of(branch_obj, permissive)?;
        if permissive {
            strip_permissive_antigravity_keywords(branch_obj);
        } else if branch_obj
            .keys()
            .any(|keyword| !is_antigravity_expressible_keyword(keyword))
        {
            return Err(DialectError::ToolSchema(
                "Code Assist parameters contain an unsupported keyword",
            ));
        }

        if let Some(branch_type) = branch_obj.remove("type") {
            merge_antigravity_type(object, &branch_type)?;
        }
        if object.get("description").is_none_or(Value::is_null)
            && let Some(description) = branch_obj.remove("description")
            && !description.is_null()
        {
            object.insert("description".to_owned(), description);
        }
        if object.get("title").is_none_or(Value::is_null)
            && let Some(title) = branch_obj.remove("title")
            && !title.is_null()
        {
            object.insert("title".to_owned(), title);
        }
        if let Some(branch_props) = branch_obj.remove("properties") {
            let Value::Object(branch_props) = branch_props else {
                return Err(DialectError::ToolSchema(
                    "properties must map names to schemas",
                ));
            };
            saw_object_branch = true;
            let parent_props = ensure_object_map(object, "properties")?;
            for (name, prop_schema) in branch_props {
                parent_props.entry(name).or_insert(prop_schema);
            }
        }
        if let Some(branch_required) = branch_obj.remove("required") {
            saw_object_branch = true;
            let names = branch_required.as_array().ok_or(DialectError::ToolSchema(
                "required must be an array of property names",
            ))?;
            for item in names {
                let Some(name) = item.as_str() else {
                    if permissive {
                        continue;
                    }
                    return Err(DialectError::ToolSchema(
                        "required must be an array of property names",
                    ));
                };
                if !seen_required.contains(name) {
                    added_required.insert(name.to_owned());
                }
            }
        }
        if let Some(branch_items) = branch_obj.remove("items")
            && !branch_items.is_null()
        {
            saw_array_branch = true;
            merge_antigravity_items(object, branch_items, permissive)?;
        }
        if let Some(branch_enum) = branch_obj.remove("enum") {
            merge_antigravity_enum(object, branch_enum)?;
        }
    }

    if saw_object_branch {
        if object.contains_key("items") || object.contains_key("enum") {
            return Err(DialectError::ToolSchema(
                "Code Assist allOf object properties conflict with array or enum constraints",
            ));
        }
        match object.get("type") {
            None | Some(Value::Null) => {
                object.insert("type".to_owned(), Value::String("object".to_owned()));
            }
            Some(Value::String(kind)) if kind == "object" => {}
            Some(_) => {
                return Err(DialectError::ToolSchema(
                    "Code Assist allOf object properties conflict with non-object schema type",
                ));
            }
        }
    } else if saw_array_branch && object.contains_key("items") {
        if object.contains_key("enum") {
            return Err(DialectError::ToolSchema(
                "Code Assist allOf array items conflict with enum constraints",
            ));
        }
        match object.get("type") {
            None | Some(Value::Null) => {
                object.insert("type".to_owned(), Value::String("array".to_owned()));
            }
            Some(Value::String(kind)) if kind == "array" => {}
            Some(_) => {
                return Err(DialectError::ToolSchema(
                    "Code Assist allOf array items conflict with non-array schema type",
                ));
            }
        }
    }

    if has_parent_required || !added_required.is_empty() {
        merged_required.extend(added_required);
        object.insert(
            "required".to_owned(),
            Value::Array(merged_required.into_iter().map(Value::String).collect()),
        );
    }

    Ok(true)
}

fn ensure_object_map<'a>(
    object: &'a mut Map<String, Value>,
    key: &str,
) -> Result<&'a mut Map<String, Value>> {
    if object.get(key).is_some_and(Value::is_null) {
        object.remove(key);
    }
    if !object.contains_key(key) {
        object.insert(key.to_owned(), Value::Object(Map::new()));
    }
    object
        .get_mut(key)
        .and_then(Value::as_object_mut)
        .ok_or(DialectError::ToolSchema(
            "schema field must map names to schemas",
        ))
}

fn merge_antigravity_type(object: &mut Map<String, Value>, branch_type: &Value) -> Result<()> {
    if branch_type.is_null() {
        return Ok(());
    }
    let Some(branch_kind) = branch_type.as_str().filter(|kind| {
        matches!(
            *kind,
            "object" | "string" | "number" | "integer" | "boolean" | "array"
        )
    }) else {
        return Err(DialectError::ToolSchema(
            "Code Assist schema type cannot be preserved",
        ));
    };
    match object.get("type") {
        None | Some(Value::Null) => {
            object.insert("type".to_owned(), Value::String(branch_kind.to_owned()));
        }
        Some(Value::String(existing)) if existing == branch_kind => {}
        Some(Value::String(existing))
            if (existing == "number" && branch_kind == "integer")
                || (existing == "integer" && branch_kind == "number") =>
        {
            object.insert("type".to_owned(), Value::String("integer".to_owned()));
        }
        Some(_) => {
            return Err(DialectError::ToolSchema(
                "Code Assist allOf branches have conflicting schema types",
            ));
        }
    }
    Ok(())
}

fn merge_antigravity_items(
    object: &mut Map<String, Value>,
    branch_items: Value,
    permissive: bool,
) -> Result<()> {
    if !branch_items.is_object() {
        if permissive {
            return Ok(());
        }
        return Err(DialectError::ToolSchema(
            "Code Assist schema type or array items cannot be preserved",
        ));
    }
    match object.get_mut("items") {
        None | Some(Value::Null) => {
            object.insert("items".to_owned(), branch_items);
        }
        Some(Value::Object(parent_items)) => {
            if let Some(Value::Array(existing_all_of)) = parent_items.get_mut("allOf") {
                existing_all_of.push(branch_items);
            } else {
                parent_items.insert("allOf".to_owned(), Value::Array(vec![branch_items]));
            }
        }
        Some(_) if permissive => {
            object.insert("items".to_owned(), branch_items);
        }
        Some(_) => {
            return Err(DialectError::ToolSchema(
                "Code Assist schema type or array items cannot be preserved",
            ));
        }
    }
    Ok(())
}

fn merge_antigravity_enum(object: &mut Map<String, Value>, branch_enum: Value) -> Result<()> {
    let Some(branch_values) = branch_enum.as_array() else {
        return Err(DialectError::ToolSchema(
            "Code Assist enum requires a string schema with string values",
        ));
    };
    match object.get_mut("enum") {
        None | Some(Value::Null) => {
            object.insert("enum".to_owned(), branch_enum);
        }
        Some(Value::Array(parent_values)) => {
            parent_values.retain(|value| {
                branch_values
                    .iter()
                    .any(|candidate| json_values_equal(value, candidate))
            });
            if parent_values.is_empty() {
                return Err(DialectError::ToolSchema(
                    "Code Assist allOf branches have conflicting enum constraints",
                ));
            }
        }
        Some(_) => {
            return Err(DialectError::ToolSchema(
                "Code Assist enum requires a string schema with string values",
            ));
        }
    }
    Ok(())
}

fn walk(schema: &mut Value, strict: bool, error: &mut Option<&'static str>) -> bool {
    walk_inner(schema, strict, false, error)
}

fn walk_inner(
    schema: &mut Value,
    strict: bool,
    permissive: bool,
    error: &mut Option<&'static str>,
) -> bool {
    let Some(object) = schema.as_object_mut() else {
        if strict {
            error.get_or_insert("schema nodes must be objects");
        }
        return false;
    };
    let mut changed = false;
    if object.get("required").is_some_and(Value::is_null) {
        object.remove("required");
        changed = true;
    }
    if strict {
        let known_type = |kind: &Value| {
            kind.as_str().is_some_and(|kind| {
                matches!(
                    kind,
                    "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                )
            })
        };
        if object.get("type").is_some_and(|kind| match kind {
            Value::Null => false,
            Value::Array(kinds) => kinds.is_empty() || kinds.iter().any(|kind| !known_type(kind)),
            kind => !known_type(kind),
        }) {
            error.get_or_insert("type must contain supported JSON schema types");
        }
        if object.get("required").is_some_and(|required| {
            required
                .as_array()
                .is_none_or(|names| names.iter().any(|name| !name.is_string()))
        }) {
            error.get_or_insert("required must be an array of property names");
        }
        if object.get("items").is_some_and(Value::is_array) || object.contains_key("prefixItems") {
            if permissive {
                object.remove("prefixItems");
                if object.get("items").is_some_and(Value::is_array) {
                    object.remove("items");
                }
                changed = true;
            } else {
                error.get_or_insert("positional tuple schemas are unsupported");
            }
        }
        match lower_constant(object, permissive) {
            Ok(lowered) => changed |= lowered,
            Err(reason) => {
                error.get_or_insert(reason);
            }
        }
    }
    for (keyword, value) in object.iter_mut() {
        match keyword.as_str() {
            "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" => {
                if let Some(children) = value.as_object_mut() {
                    for child in children.values_mut() {
                        changed |= walk_inner(child, strict, permissive, error);
                    }
                } else if strict {
                    error.get_or_insert("schema field must map names to schemas");
                }
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                if permissive && keyword == "allOf" {
                    if let Some(children) = value.as_array_mut() {
                        for child in children.iter_mut().filter(|child| child.is_object()) {
                            changed |= walk_inner(child, strict, permissive, error);
                        }
                    }
                } else if let Some(children) = value.as_array_mut() {
                    if strict && children.is_empty() {
                        error.get_or_insert("schema field must contain schemas");
                    }
                    for child in children {
                        changed |= walk_inner(child, strict, permissive, error);
                    }
                } else if strict {
                    error.get_or_insert("schema field must be an array of schemas");
                }
            }
            "items"
            | "additionalItems"
            | "additionalProperties"
            | "unevaluatedItems"
            | "unevaluatedProperties"
            | "contains"
            | "not"
            | "if"
            | "then"
            | "else"
            | "propertyNames" => {
                if value.is_object() {
                    changed |= walk_inner(value, strict, permissive, error);
                } else if keyword == "items"
                    && let Some(children) = value.as_array_mut()
                {
                    for child in children {
                        changed |= walk_inner(child, strict, permissive, error);
                    }
                }
            }
            "dependencies" => {
                if let Some(dependencies) = value.as_object_mut() {
                    for dependency in dependencies.values_mut().filter(|value| value.is_object()) {
                        changed |= walk_inner(dependency, strict, permissive, error);
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

fn lower_constant(
    object: &mut Map<String, Value>,
    permissive: bool,
) -> std::result::Result<bool, &'static str> {
    let Some(constant) = object.get("const") else {
        return Ok(false);
    };
    let Some(text) = constant.as_str() else {
        if permissive {
            if !constant_matches_type(constant, object.get("type")) {
                return Err("const conflicts with schema type");
            }
            if object.get("enum").is_some_and(|values| {
                values
                    .as_array()
                    .is_none_or(|values| !values.iter().any(|v| json_values_equal(v, constant)))
            }) {
                return Err("const conflicts with enum");
            }
            let constant = constant.clone();
            object.remove("const");
            object.insert("enum".to_owned(), Value::Array(vec![constant]));
            return Ok(true);
        }
        return Err("only string const values are supported");
    };
    let admits_string = match object.get("type") {
        None => true,
        Some(Value::String(kind)) => kind.eq_ignore_ascii_case("string"),
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| {
            kind.as_str()
                .is_some_and(|kind| kind.eq_ignore_ascii_case("string"))
        }),
        _ => false,
    };
    if !admits_string {
        return Err("string const conflicts with schema type");
    }
    if object.get("enum").is_some_and(|values| {
        values
            .as_array()
            .is_none_or(|values| !values.contains(constant))
    }) {
        return Err("const conflicts with enum");
    }
    let length = text.chars().count() as u64;
    if object
        .get("minLength")
        .and_then(Value::as_u64)
        .is_some_and(|min| length < min)
        || object
            .get("maxLength")
            .and_then(Value::as_u64)
            .is_some_and(|max| length > max)
    {
        return Err("const conflicts with string length bounds");
    }
    let constant = constant.clone();
    object.remove("const");
    object.insert("type".to_owned(), Value::String("string".to_owned()));
    object.insert("enum".to_owned(), Value::Array(vec![constant]));
    Ok(true)
}

fn constant_matches_type(constant: &Value, declared_type: Option<&Value>) -> bool {
    let matches_kind = |kind: &str| match kind.to_ascii_lowercase().as_str() {
        "null" => constant.is_null(),
        "boolean" => constant.is_boolean(),
        "integer" => {
            constant.as_i64().is_some()
                || constant.as_u64().is_some()
                || constant
                    .as_f64()
                    .is_some_and(|n| n.is_finite() && n.fract() == 0.0)
        }
        "number" => constant.is_number(),
        "string" => constant.is_string(),
        "array" => constant.is_array(),
        "object" => constant.is_object(),
        _ => false,
    };
    match declared_type {
        None => true,
        Some(Value::String(kind)) => matches_kind(kind),
        Some(Value::Array(kinds)) => kinds
            .iter()
            .any(|kind| kind.as_str().is_some_and(matches_kind)),
        _ => false,
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            na == nb
                || na
                    .as_f64()
                    .zip(nb.as_f64())
                    .is_some_and(|(fa, fb)| fa == fb)
        }
        _ => a == b,
    }
}

#[must_use]
pub(crate) fn object_root(schema: &Value) -> bool {
    object_root_inner(schema, true)
}

fn object_root_inner(schema: &Value, infer_root: bool) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };
    match object.get("type") {
        Some(Value::String(kind)) => return kind == "object",
        Some(Value::Null) | None => {}
        _ => return false,
    }
    for keyword in ["oneOf", "anyOf"] {
        if let Some(branches) = object.get(keyword).and_then(Value::as_array) {
            return !branches.is_empty()
                && branches
                    .iter()
                    .all(|branch| object_root_inner(branch, false));
        }
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        return branches
            .iter()
            .any(|branch| object_root_inner(branch, false));
    }
    infer_root && !object.contains_key("$ref")
}
