# Volna AI identity

![Volna AI app icon](icon-256.png)

The three rising waves identify **Volna AI**. The dotted circle and the `patternvo.id` wordmark on the [cover](../volna.svg) identify the studio. Keep these signatures separate. On a small surface such as a menu bar, use the wave by itself.

| Use | Artwork |
|:---|:---|
| Product avatar, launcher or dock | [Vector icon](icon.svg) · [1024 px](icon-1024.png) · [256 px](icon-256.png) |
| Product on a dark background | [Horizontal wordmark](volna-on-dark.svg) · [Gradient mark](mark.svg) |
| Product on a white background | [Horizontal wordmark](volna-on-light.svg) |
| Status bar or small inline button | [Monochrome mark](mono.svg) · inherits `currentColor` when inlined |
| GitHub, docs and press | [Cover SVG](../volna.svg) · [Cover PNG](../cover.png) |

The mark uses a 64 × 64 viewBox. Preserve the proportions and leave at least 8 units of clear space. Use the monochrome path below 24 px. Keep the waves stationary while idle.

For web UI, import [volna.css](volna.css) and put the `volna` class on a container to scope the palette. Use `--volna-night` and `--volna-ink` for surfaces and text. Reserve the gradient for the mark or a single accent. On a light surface use `--volna-blue` for the accent.

```html
<link rel="stylesheet" href="assets/brand/volna.css">
<div class="volna">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/volna-on-dark.svg">
    <img src="assets/brand/volna-on-light.svg" width="207" height="48" alt="Volna AI">
  </picture>
</div>
```
