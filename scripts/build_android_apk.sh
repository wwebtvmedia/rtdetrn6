#!/bin/bash
# ============================================================================
# build_android_apk.sh — Bundle latest Static INT8 QDQ ONNX into Android app
#                        and build installable APK (optionally `adb install`).
#
# Usage:
#   ./scripts/build_android_apk.sh
#   ./scripts/build_android_apk.sh --onnx build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx
#   ./scripts/build_android_apk.sh --install
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_ROOT="$REPO_ROOT/android_app"
ASSETS_DIR="$APP_ROOT/app/src/main/assets"

ONNX_PATH="$REPO_ROOT/build/rtdetr_n6_export/rtdetr_n6_depth_int8.onnx"
DO_INSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --onnx) ONNX_PATH="$2"; shift 2 ;;
    --install) DO_INSTALL=1; shift ;;
    *) echo "Usage: $0 [--onnx <path_to_int8.onnx>] [--install]"; exit 1 ;;
  esac
done

export ANDROID_HOME="${ANDROID_HOME:-/home/pc/Android/Sdk}"
export ANDROID_SDK_ROOT="$ANDROID_HOME"

if [ ! -f "$ONNX_PATH" ]; then
  echo "[ERR] Missing INT8 QDQ ONNX model: $ONNX_PATH"
  echo "      Run ./scripts/download_test_compile_n6.sh --from local --skip-n6 first."
  exit 1
fi

mkdir -p "$ASSETS_DIR" "$REPO_ROOT/build"
cp -f "$ONNX_PATH" "$ASSETS_DIR/rtdetr_n6_depth_int8.onnx"
echo "[OK] Bundled ONNX model -> $ASSETS_DIR/rtdetr_n6_depth_int8.onnx ($(stat -c%s "$ONNX_PATH") bytes)"

# Locate gradle wrapper or cached Gradle 8.11.1
GRADLE_CMD=""
if [ -x "$APP_ROOT/gradlew" ]; then
  GRADLE_CMD="$APP_ROOT/gradlew"
else
  CACHED_GRADLE="$(find /home/pc/.gradle/wrapper/dists/gradle-8.11.1-bin -maxdepth 4 -name gradle -type f 2>/dev/null | head -n 1 || true)"
  if [ -n "$CACHED_GRADLE" ]; then
    GRADLE_CMD="$CACHED_GRADLE"
  elif command -v gradle >/dev/null 2>&1; then
    GRADLE_CMD="$(command -v gradle)"
  else
    echo "[ERR] Neither ./gradlew nor gradle found!"
    exit 1
  fi
fi

echo "[INFO] Building Android APK with $GRADLE_CMD (ANDROID_HOME=$ANDROID_HOME)..."
(cd "$APP_ROOT" && "$GRADLE_CMD" assembleDebug --no-daemon)

APK_SRC="$APP_ROOT/app/build/outputs/apk/debug/app-debug.apk"
APK_OUT="$REPO_ROOT/build/rtdetr_n6_depth_android.apk"
cp -f "$APK_SRC" "$APK_OUT"

echo "[OK] Android APK ready: $APK_OUT ($(stat -c%s "$APK_OUT") bytes)"

if [ "$DO_INSTALL" = "1" ]; then
  echo "[INFO] Installing APK onto connected Android device via adb..."
  adb install -r "$APK_OUT"
  adb shell am start -n com.rtdetrn6.depthcam/.MainActivity
  echo "[OK] Launched RT-DETR N6 Depth app on phone!"
fi
