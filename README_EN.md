# Held Bodies

This is not a demonstration of automatic motion echo or body detection, but a set of performance rules about "leaving, departing, finding, and acknowledging."

> Each time the performer's palm or finger touches the hollow square on screen, the current body pose is recorded and sent to the left archive, and the next square appears at a new location. The trace does not flicker or follow the live body. Only when the performer leaves and returns to the same screen position, camera distance, and pose—and holds that match steadily—does the trace turn grey and disperse. Opening and then closing a fist remains as a second recording method.

These images are poses that actually happened, so the work does not call them Fisher's "lost futures" directly. They are traces of the past that have not yet been re-acknowledged by the present body. Repetition is not a deletion command: the performer must re-inhabit the same spatial relationship and body shape before the trace no longer needs external images to exist.

Three kinds of bodies have distinct roles:

- **Black and white camera body**: the present body in motion, searching.
- **Red and green coloured body**: a real body trace frozen at the moment of touching a square or making a fist.
- **Grey particles**: the process of re-absorption and release after the present body successfully matches a trace.

The tracking layer uses the One Euro adaptive filter: slow movements result in more stable output, while fast movements automatically reduce smoothing delay. The default MediaPipe Full model improves human body detection at distance, from the side, and during turns.

## How to Play

1. **Main method**: Find the unique hollow square on screen. Extend your hand and hold it steady for a few frames to freeze your current pose and send it to the left archive. The next square then appears at a new location based on your hip position, arm direction, and contact speed at that moment.
2. **Alternative method**: Open one hand completely, then make a fist with any hand to also freeze the current pose at your current location. Both hands do not need to close into fists simultaneously.
3. Leave the frozen body behind; it stays still, does not flicker, and does not follow you. It always remains behind the live body.
4. Repeat this action at other locations to leave up to four body traces.
5. Choose one trace and return to its screen position and camera distance, then re-create its pose.
6. Hold the match for about 0.8 seconds and the coloured trace turns grey and disperses into particles; if the match is not accurate enough, the trace remains.

When multiple traces exist at the same time, the layer closest to the present body will brighten steadily and show a fine grey outline; it does not flicker. After a successful match, grey particles move outward from the edges, shoulders, and wrists of that body, appearing only outside the outline of the live body, so the actual performer always remains in front.

You can walk around the room. The system detects the human body every frame, and maintains continuous tracking for about 0.5 seconds even when turning, temporarily occluded, or passing the edge of the frame. Only after leaving the frame for a long time does the system enter `SEARCHING` state.

## Startup

```bash
cd "/Users/caihaochen/Downloads/body disappear"
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

If the default camera does not open:

```bash
python main.py --camera 1
```

If the Full model runs at low frame rate on older computers, switch back to Lite:

```bash
python main.py --model models/pose_landmarker_lite.task
```

If the room is dim and you lose tracking briefly when turning, increase the continuous tracking buffer to about 1 second:

```bash
python main.py --tracking-grace 30
```

## Code Structure

- `main.py`: startup program and camera handling.
- `tracking.py`: configuration, human body tracking, and motion analysis.
- `visuals.py`: body memory, screen rendering, and touch interaction.
- `audio.py`: touch feedback sounds.
- `test_all.py`: automated testing, run via `python -m unittest test_all`.

## Keyboard Shortcuts

- `F`: toggle fullscreen; on macOS if the screen ratio differs from the camera, letterboxing appears as black without stretching the body image.
- `D`: show or hide debug status
- `M`: show or hide MediaPipe human body mask
- `S`: switch between particle main view and curve analysis view
- `I`: show or hide technical information (hidden by default during performance)
- `R`: clear current live memory and re-establish the motion flow
- `Q` / `Esc`: quit

## References

The following are recommended readings related to the project, organized alphabetically by author surname and formatted according to Harvard conventions. When citing, please note the author and year in the text according to what you have actually read and used.

Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F. and Grundmann, M. (2020) 'BlazePose: On-device real-time body pose tracking', *arXiv preprint*, arXiv:2006.10204. Available at: https://doi.org/10.48550/arXiv.2006.10204.

Casiez, G., Roussel, N. and Vogel, D. (2012) '1 € filter: A simple speed-based low-pass filter for noisy input in interactive systems', in *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*. New York: ACM, pp. 2527–2530. Available at: https://doi.org/10.1145/2207676.2208639.

Dixon, S. (2007) *Digital Performance: A History of New Media in Theater, Dance, Performance Art, and Installation*. Cambridge, MA: MIT Press. Available at: https://mitpress.mit.edu/9780262042352/digital-performance/ (Accessed: 25 November 2026).

Fdili Alaoui, S., Bevilacqua, F., Bermudez Pascual, B. and Jacquemin, C. (2013) 'Dance interaction with physical model visuals based on movement qualities', *International Journal of Arts and Technology*, 6(4), pp. 357–387. Available at: https://doi.org/10.1504/IJART.2013.058284.

Foster, S.L. (2011) *Choreographing Empathy: Kinesthesia in Performance*. London: Routledge. Available at: https://www.routledge.com/Choreographing-Empathy-Kinesthesia-in-Performance/Foster/p/book/9780415596565 (Accessed: 25 November 2026).

Françoise, J., Fdili Alaoui, S., Schiphorst, T. and Bevilacqua, F. (2014) 'Vocalizing dance movement for interactive sonification of Laban effort factors', in *Proceedings of the 2014 Conference on Designing Interactive Systems*. New York: ACM, pp. 1079–1082. Available at: https://doi.org/10.1145/2598510.2598582.

Höök, K. (2018) *Designing with the Body: Somaesthetic Interaction Design*. Cambridge, MA: MIT Press. Available at: https://doi.org/10.7551/mitpress/11481.001.0001.

Manning, E. (2009) *Relationscapes: Movement, Art, Philosophy*. Cambridge, MA: MIT Press. Available at: https://doi.org/10.7551/mitpress/9780262134903.001.0001.

Schneider, R. (2011) *Performing Remains: Art and War in Times of Theatrical Reenactment*. London: Routledge. Available at: https://www.routledge.com/Performing-Remains-Art-and-War-in-Times-of-Theatrical-Reenactment/Schneider/p/book/9780415404426 (Accessed: 25 November 2026).

Taylor, D. (2003) *The Archive and the Repertoire: Performing Cultural Memory in the Americas*. Durham, NC: Duke University Press. Available at: https://www.dukeupress.edu/The-Archive-and-the-Repertoire/ (Accessed: 25 November 2026).

## Supplementary Materials

<details>
<summary>Project Concept (Chinese)</summary>

# 被留下的身体

## 创意

这是一个简单的表演，关于留下一个身体，然后去寻找它。

表演者可以用握拳或触碰屏幕上的方格来保存一个身体姿态。保存的身体停留在被记录的位置。它不会跟随实时身体或闪烁。表演者随后走开，尝试回到相同的位置、距离摄像头的远近程度和姿态。

当匹配保持足够长的时间时，保存的身体变成灰色，分解成小颗粒，然后消失。如果匹配不够好，身体保留在屏幕上。

保存的姿态并非意味着是一种预测或每种记忆的象征。它只是几秒钟前真正发生过的一个姿态。

## 显示什么

- 实时身体是黑白的。
- 保存的身体保留四种颜色组合中的一种。
- 灰色轮廓显示离实时身体最近的保存身体。
- 灰色颗粒显示一次成功的释放。
- 蓝线显示最近的手腕和脚踝移动。
- 身体矩形内的线来自移动、深度和蒙版边缘。它们不是随机装饰。

屏幕的其余部分是黑色的。实时身体总是绘制在保存的身体前面。

## 交互

1. 用任意一只手触碰屏幕上任何地方的一个方格。停留在那里几帧以保存当前身体。
2. 或者打开一只手，然后握拳。这也会保存当前身体。
3. 离开保存的身体。
4. 回到它并复制其位置、大小和姿态。
5. 保持匹配约 0.8 秒以释放它。

打开手掌再握拳的动作只保存一次。在保存下一个身体之前，手必须再次打开。触碰方格也有短暂的冷却时间，所以一次触碰不会多次保存同一个身体。同时只显示一个方格；成功触碰后，下一个方格会出现在受表演者髋部位置、手臂方向和接触速度影响的随机位置。

最多可以同时保存四个身体。如果保存第五个，最旧的将被移除。触碰方格也会创建一个小的滚动动作乐谱：方格的声音索引记录事件，线长使用手腕速度，线方向显示哪只手触碰了它。成功触碰立即播放一个短的电子短语：连续的方格在低节奏低音和高琶音之间交替，循环通过七个音高。接触期间手腕运动越快，声音越明亮、更有冲击力。短语使用 120 BPM 八分音符间距，但从触碰开始，连续触碰重叠；没有自动背景节拍。

## 表演

表演者首先在不同的地方做出几个不同的姿态。然后他们留下它们，走动，选择一个回到。成功的匹配移除一个身体；其他身体保留以备以后使用。

该项目不试图理解一个姿态的情感意义或保持表演者的完整记录。它只是记录、留下和释放短身体时刻。

</details>

<details>
<summary>Design Verification History</summary>

The following is an early design log. Some interaction details and test counts have evolved with the project; the current usage is as described earlier in this file.

# Design QA — Single Full-Body Rectangle

- Source visual truth: the five supplied references, led by `/Users/caihaochen/Desktop/23e96f020c8feb31e0fcc100a618caf0.jpg`
- Source dimensions: 1280 × 2781 px
- Normalized source crop: `/tmp/body-disappear-quadrilateral-reference.jpg`, 1280 × 720 px
- Implementation screenshot: `/tmp/body-disappear-memory-match-preview.jpg`
- Multi-memory palette and fist-state screenshot: `/tmp/body-disappear-palette-fist-preview.jpg`
- Touch-rail three-state screenshot: `/tmp/body-disappear-touch-rail-preview.jpg`
- Supplied motion-score video: `/Users/caihaochen/Downloads/ScreenRecording_11-24-2026 13-15-04_1.MP4`
- Video contact sheet: `/tmp/body-reference-video-contact-sheet.jpg`
- Five-contact node-score preview: `/tmp/body-disappear-node-score-preview.jpg`
- Implementation viewport: three 480 × 720 px portrait states shown side by side; runtime remains camera-native
- States: body held, performer moved away, successful match dissolving
- Runtime: native OpenCV camera application; browser checks and browser console are not applicable

## Full-view comparison evidence

The implementation uses one continuous rectangle around the complete tracked body, not separate anatomical windows. The rectangle contains monochrome live camera, delayed body echo, horizontal time slices, edge-derived vertical streaks, heavy anatomical interruption blocks, mask-confidence contours, real trajectory curves, temporal red/green fragments, and cobalt measurements. The rest of the stage remains pure black.

## Focused-region evidence

The portrait preview isolates the same body region as the user's detail crop. It confirms the central head interruption, shoulder masses, narrow waist cut, two long leg blocks, dense vertical edge pulls, looping body contours, temporal colour leaks, and horizontal time offsets.

The three-state interaction preview additionally confirms that the coloured body remains at the capture location without blinking while the live body travels elsewhere. On a sustained position/scale/pose match, the held image becomes monochrome and begins deterministic particle removal.

The touch-rail preview confirms a second three-step sequence: approach a circulating hollow cell, actively contact it with a tracked wrist, and send the captured body toward the left archive while the live body continues moving. The line automatically chooses the less occupied side of the performer, so it remains reachable without permanently covering the body.

The supplied video adds a persistent score structure: gestures accumulate instead of replacing one another, a vertical playhead identifies the current writing position, and different heights retain different interaction values. The implementation translates that structure into five node lanes on the existing black stage. Each rail contact appends its actual segmentation silhouette to the corresponding lane; the event chain shows node order while retaining the separate full-size held body used by the project's return-and-release concept.

Depth ordering is fixed as room trace, held bodies, then live camera body. Held images are darker and softer; the current segmented body is fully opaque above them, while the rest of its rectangle remains translucent enough to preserve spatial context.

## Required fidelity surfaces

- Fonts and typography: narrow cobalt metric labels remain subordinate to the moving body image.
- Spacing and layout rhythm: one padded bounding rectangle follows the mask from the top of the head to the feet and from the leftmost to rightmost limb.
- Colors and visual tokens: exterior is RGB 0/0/0; rectangle content is high-contrast monochrome; green marks newly present/currently brightening body pixels, red marks delayed/departing pixels, and cobalt is reserved for measurements.
- Image quality and asset fidelity: the rectangle contains live camera pixels and delayed camera frames; no generated body asset or placeholder is used.
- Copy and content: only the performance state and four live measurement labels remain. Social-media chrome is excluded.

## Semantic motion mapping

- Rectangle location and dimensions: the live segmentation-mask bounding box plus proportional padding.
- Horizontal slice displacement: current whole-body motion energy.
- Black interruption blocks: centres follow head, shoulders, hip and ankle landmarks; opacity increases with local stillness, while moving block edges expose displaced time.
- Horizontal line length: smoothed screen-plane speed of the corresponding joint.
- Vertical streak positions: actual segmentation-mask edges; length is MediaPipe z-depth plus inferred body proximity.
- Black contour loops: four real segmentation-confidence thresholds, not decorative paths.
- Green fragments: current-body regions appearing or brightening relative to the delayed frame.
- Red fragments: delayed-body regions departing or brighter in the earlier frame.
- Held-body colour: local camera contrast and segmentation-edge registration frozen at the fist event.
- Match desaturation: progress toward the required 24 consecutive matching frames.
- Dissolve particles: a fixed spatial threshold removes pixels monotonically, so the trace never flickers before release.
- Target selection: the nearest eligible memory receives a persistent one-pixel grey contour and modest brightness lift.
- Foreground-safe release: particles emit from stored edges, shoulders, and wrists, move radially outward/upward, and are rejected wherever the current live-body mask is present.
- Successive held bodies use four deterministic palette pairs; the active fist state changes the top rule and text from cobalt to red.
- Curved traces: actual recent wrist and ankle paths.
- `PROX`, `L.VEL`, `R.VEL`, `SPAN`: live proximity, left/right wrist velocity, and wrist span.
- Touch-rail cell coordinates: five deterministic positions scrolling cyclically along the rail.
- Active cell: the nearest wrist is inside the contact radius after deliberate wrist motion and remains there for five frames.
- Cell tail length: measured speed of the wrist currently nearest that cell.
- Left archive translation: the stored silhouette interpolates from its capture location to one of three left-side lanes; its pose data remains available for later spatial and pose matching.
- Node-score silhouette: cropped directly from the segmentation mask on the successful contact frame.
- Node-score lane: touched rail-node index, from 1 at the upper lane to 5 at the lower lane.
- Node-score event chain: chronological sequence of touched node heights.
- Event marker radius and tail length: measured wrist speed; tail direction indicates left or right wrist.
- Red score playhead: latest recorded event, not a match score or confidence value.

## Comparison history

1. Earlier implementation exposed the full camera frame; removed after the black-background request.
2. Second implementation split the body into nine independent windows; removed after clarification that the complete body should sit inside one rectangle.
3. Final implementation uses one responsive full-body rectangle and restores the complete previous glitch language inside it.
4. The focused detail pass adds the reference's anatomical black masses, contour loops and sparse red/green temporal evidence without introducing random decoration.
5. Final capture confirms one boundary, a pure-black exterior, full-body camera content, and semantic live lines. No actionable P0, P1, or P2 mismatch remains within the performance constraint.

## Residual P3 polish

- The rectangle becomes wide when the performer fully extends both arms because it intentionally contains the complete body.
- The QA input frame already contains reference linework, so the preview appears denser than it will with a clean camera feed.

## Verification

- Python compilation: passed
- Automated interaction, tracking, single-window, and touch-rail suite: 28/28 passed
- Outside-black assertion: passed
- Near-body rectangle area is larger than far-body rectangle area: passed

final result: passed

</details>
