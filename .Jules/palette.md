# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2026-02-13 - Focus Visible Outline
**Learning:** For UI accessibility across static pages and HTML templates that lack standard base stylesheets, injecting a global  with a uniform  and  is highly effective. However, ensuring it matches  mode and uses properly escaped string templates (e.g. `{{ }}` in Python f-strings) is critical to prevent syntax errors.
**Action:** Next time you implement global styles in dynamically generated templates, verify the template syntax escaping needs and always verify the dark mode color values align with expected computed values in standard browsers.
## 2026-02-13 - Focus Visible Outline
**Learning:** For UI accessibility across static pages and HTML templates that lack standard base stylesheets, injecting a global `*:focus-visible` with a uniform `outline` and `outline-offset` is highly effective. However, ensuring it matches `.dark` mode and uses properly escaped string templates (e.g. `{{ }}` in Python f-strings) is critical to prevent syntax errors.
**Action:** Next time you implement global styles in dynamically generated templates, verify the template syntax escaping needs and always verify the dark mode color values align with expected computed values in standard browsers.
