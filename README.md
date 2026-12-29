# RadianTXT Texture Atlas

An add-on for **Blender 4.4+** that combines (bakes/packs) multiple selected mesh objects into a **single shared texture atlas and material**, optimizing performance and simplifying 3D model exports.

---

## Key Features

* **Fast Mode (No Cycles):** When materials use compatible setups, the atlas is generated directly using `numpy` from the source textures, achieving very fast creation times.
* **Cycles Fallback (Optional):** If a material uses complex or unsupported nodes (such as normal maps, procedural nodes, or vertex color gradients), it can automatically fall back to Cycles baking when enabled.
* **Smart Shelf Packing:** Reuses space for identical faces and automatically picks the smallest resolution (up to the configured maximum) that preserves **100% of the original detail**.
* **Multi-Channel Principled BSDF Support:**
  * Base Color (with the `Alpha` channel packed into the same PNG texture)
  * Roughness (`_roughness`)
  * Metallic (`_metallic`)
  * Specular IOR Level (`_specular`)
  * Transmission Weight (`_transmission`)
  * Emission Color (`_emission`)
  * Normal Map (`_normal`, when using Cycles)
* **Data Protection:** Original objects and materials are not modified until the atlas is successfully generated. Old materials are marked with `Fake User` to prevent losing them when closing the file.
* **Real-Time Progress & Cancellation:** Displays the progress percentage in Blender's status bar and can be canceled at any time by pressing `Esc`.

---

## Requirements

* **Blender:** version `4.4.0` or higher.
* **Dependencies:** `numpy` (included with Blender by default).

---

## Installation

1. Download or save the script as `RadianTXTTextureAtlas.py`.
2. Open Blender and go to **Edit > Preferences > Add-ons**.
3. Click **Install...** (or *Install from Disk* in recent versions) and select `RadianTXTTextureAtlas.py`.
4. Enable the checkbox for **Material: RadianTXT Texture Atlas**.

---

## Usage

1. In the **3D Viewport**, select one or more mesh objects (`Mesh`) that have faces.
2. Open the sidebar (`N`) and go to the **RadianTXT** tab.
3. Configure the options:
   * **Max Resolution:** Maximum atlas resolution (`1024`, `2048`, `4096`, or `8192`). The add-on will use the smallest one possible that keeps full detail.
   * **Bake Margin:** Padding in pixels around each piece to prevent edge bleeding (default `4`).
   * **Permitir Cycles (lento):** Enable this only if you have materials with nodes that fast mode does not support. *(Note that this may temporarily freeze Blender while baking).*
4. Click **Load** to generate the atlas:
   * A new UV map named `RadianTXT_Atlas_UV` and a shared material named `RadianTXT_Atlas_Material` will be created.
   * Generated images are automatically packed (`pack()`) into the `.blend` file.
   * You can press `Esc` at any time to cancel the operation.
5. *(Optional)* Click **Export Texture** to save the main atlas and all extra maps as `.png` files.

---

## Notes on Fast Mode

To take advantage of fast mode (without Cycles), materials must:

* Have a **Principled BSDF** connected directly to the **Material Output**.
* Not use normal maps (nothing linked to `Normal`).
* Use only flat image textures (`FLAT`), constant colors/values, uniform per-face vertex attributes, `Mix` / `Multiply` nodes, and 2D `UV` / `Mapping` coordinates.

If any material does not meet these requirements and **Permitir Cycles** is disabled, the exact reason will be automatically copied to the clipboard for easier troubleshooting.

---

## Author

**RadianTXT** — Version `2.3.0`