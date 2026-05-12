# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2026-02-13 - Focus Visible Outline Color Consistency\n**Learning:** When injecting CSS across different parts of a project that use distinct color logic (some using CSS variables, others using hardcoded hexes), the injected colors must be manually adapted to the target context (e.g., hardcoding  where  is not defined). Similarly, assertions on dynamic CSS styles evaluated via Playwright's  in Chromium return RGB format strings (e.g., ), not the original hex values.\n**Action:** When retrofitting styles across disparate templates, verify the CSS context of each target file and write automated visual tests that assert RGB formats when querying computed styles.

## 2026-02-13 - Focus Visible Outline Color Consistency
**Learning:** When injecting CSS across different parts of a project that use distinct color logic (some using CSS variables, others using hardcoded hexes), the injected colors must be manually adapted to the target context (e.g., hardcoding `#2563eb` where `var(--primary)` is not defined). Similarly, assertions on dynamic CSS styles evaluated via Playwright's `getComputedStyle` in Chromium return RGB format strings (e.g., `rgb(37, 99, 235)`), not the original hex values.
**Action:** When retrofitting styles across disparate templates, verify the CSS context of each target file and write automated visual tests that assert RGB formats when querying computed styles.
