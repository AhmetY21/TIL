# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-06-02 - Adding global focus-visible styling
**Learning:** When injecting CSS into Python f-string templates, especially for pseudo-classes that require brackets (e.g., ), the CSS curly braces must be explicitly escaped as  and  to avoid runtime formatting errors and template crashes.
**Action:** Always verify f-string template modifications with automated or manual tests to ensure braces are correctly escaped and the HTML generates successfully.

## 2026-02-13 - Adding global focus-visible styling
**Learning:** When injecting CSS into Python f-string templates, especially for pseudo-classes that require brackets (e.g., `*:focus-visible { ... }`), the CSS curly braces must be explicitly escaped as `{{` and `}}` to avoid runtime formatting errors and template crashes.
**Action:** Always verify f-string template modifications with automated or manual tests to ensure braces are correctly escaped and the HTML generates successfully.
