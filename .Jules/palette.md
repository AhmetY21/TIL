# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-05-04 - Adding universal focus-visible outlines
**Learning:** Implementing `*:focus-visible` globally provides consistent, accessible focus rings across all interactive elements for keyboard users, without disrupting mouse/touch interactions.
**Action:** When retrofitting accessibility into custom UI shells (e.g.,  and python HTML generators), apply  with corresponding  overrides if necessary, and strictly escape CSS inside Python f-strings as .

## 2026-05-04 - Adding universal focus-visible outlines
**Learning:** Implementing `*:focus-visible` globally provides consistent, accessible focus rings across all interactive elements for keyboard users, without disrupting mouse/touch interactions.
**Action:** When retrofitting accessibility into custom UI shells (e.g., `index.html` and python HTML generators), apply `*:focus-visible` with corresponding `.dark` overrides if necessary, and strictly escape CSS inside Python f-strings as `{{...}}`.
