# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-06-15 - Adding Universal Focus States
**Learning:** When adding keyboard navigation accessibility (a11y) global focus rings (`*:focus-visible`) to projects combining static shells (like `index.html`) and dynamically generated HTML logic (like via Python f-string templates in `generate_lesson.py`), it is critical to implement the changes uniformly across all contexts to ensure a cohesive user experience. Different CSS contexts may require different approaches—such as utilizing CSS variables in static files versus using hardcoded hex color values (and their explicit `.dark` mode variants) in template generators lacking those variables.
**Action:** When adding global CSS micro-interactions, always verify both the static entry points and any dynamic markup generators, ensuring the styling accounts for the specific CSS variable context and theme environments available in each file.
