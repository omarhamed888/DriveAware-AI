---
name: DriveAware AI
description: An academic demonstration of eye and yawn classification and timed fatigue alerts.
colors:
  blue: "#2259df"
  soft: "#ebf1ff"
  validation: "#0b9486"
  green: "#097154"
  ready: "#e1f6ed"
  missing: "#b0490a"
  danger: "#b51e31"
  canvas: "#f5f7fb"
  paper: "#ffffff"
  ink: "#12203a"
  muted: "#56667f"
  line: "#dfe5ef"
  dusk: "#122039cc"
typography:
  display:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(34px, 3.1vw, 49px)"
    fontWeight: 800
    lineHeight: 1.1
    letterSpacing: "-0.036em"
  headline:
    fontFamily: "Manrope, sans-serif"
    fontSize: "29px"
    fontWeight: 800
    lineHeight: 1.3
    letterSpacing: "-0.03em"
  title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "19px"
    fontWeight: 800
    lineHeight: 1.4
    letterSpacing: "-0.03em"
  reading:
    fontFamily: "Manrope, sans-serif"
    fontSize: "clamp(27px, 2.15vw, 38px)"
    fontWeight: 800
    lineHeight: 1.25
    letterSpacing: "-0.035em"
  label:
    fontFamily: "Manrope, sans-serif"
    fontSize: "14px"
    fontWeight: 700
  detail:
    fontFamily: "Manrope, sans-serif"
    fontSize: "13px"
    fontWeight: 500
rounded:
  control: "10px"
  image: "12px"
  panel: "16px"
  badge: "24px"
spacing:
  compact: "8px"
  actions: "12px"
  mobile: "16px"
  section: "22px"
  inset: "24px"
components:
  live-link:
    backgroundColor: "{colors.blue}"
    textColor: "{colors.paper}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "9px 17px"
  video-link:
    backgroundColor: "{colors.dusk}"
    textColor: "{colors.paper}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "9px 17px"
  current-page:
    backgroundColor: "{colors.soft}"
    textColor: "{colors.blue}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "10px 14px"
  file-status:
    backgroundColor: "{colors.ready}"
    textColor: "{colors.green}"
    rounded: "{rounded.badge}"
    padding: "7px 13px"
  readings:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "23px 0"
  model-select:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    width: "168px"
---

# DriveAware AI

## Overview

**Creative North Star: "The Automotive Test Report"**

The presenter can start a demonstration from the same page an evaluator uses to check the evidence. One dusk road photograph frames the choice of webcam or video.

Below it, a quiet report gives each reading a name, a value and a source. Fine dividers keep related results together.

**Key Characteristics**

- One wide panorama with two clear actions
- White paper, navy text and thin rules
- Tabular figures with test labels and units

## Colors

**Primary.** Cobalt marks the live action, links and the current page. The active navigation row uses a pale blue background.

**Secondary.** Teal distinguishes validation from training. Green and amber identify available and missing files. Red marks a drowsy alert.

**Neutral.** White panels sit on a cool gray canvas. Navy carries the results and muted slate carries their sources.

## Typography

Use locally hosted Manrope throughout, including charts. Reserve the display size for the panorama. Page headings lead section titles. Give readings tabular figures and keep their smaller source lines visible. Use sentence case except for navigation groups and technical identifiers.

## Layout

On desktop, a collapsible sidebar (268px from 992px up) sits beside a fluid report capped at 1440px. The readings share one row. Training curves get 1.7 times the width of the file list.

At 800px and below, stack readings with values aligned right. On phones, keep the actions first, then readings, training curves and files. At 620px and below, place the car below the controls and let the chart selector wrap. At 380px and below, drop optional icons to preserve labels.

## Elevation & Depth

Separate panels with single hairlines and whitespace. Keep them flat. Darken the photograph behind the copy as the crop narrows.

## Shapes

Use broad rounded corners for report panels, tighter corners for controls and a compact pill for file readiness. Pair rounded symbols with readable labels.

## Components

- **Navigation.** Group routes under Workspace and Research. Fill the current icon and preserve a visible keyboard focus ring.
- **Actions.** Pair solid blue Live monitoring with outlined Analyze video. Use white focus outlines over the photograph. Disable the hover transition for reduced motion.
- **Training chart.** Keep the model selector beside the title when space allows. Use solid blue circles for training and dashed teal lines with diamonds for validation. Show both values together on hover by epoch.
- **Model files.** Pair each filename or model name with a dot and a written status. The header summarizes availability.
- **Live readings.** Show the state and its reason above the measures. Use a dash for unavailable values and a neutral Unknown state when tracking fails.

## Do's and Don'ts

- Do name the classifier and test set beside each accuracy.
- Do keep the sample option reachable without a webcam.
- Don't present image accuracy as validation for road use.
- Don't use the panorama as a prediction frame.
