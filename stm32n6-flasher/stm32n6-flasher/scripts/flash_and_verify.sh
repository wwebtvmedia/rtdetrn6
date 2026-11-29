#!/bin/bash
# flash_and_verify.sh - Helper script for the stm32n6-flasher skill

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <FSBL_BIN> <APP_BIN>"
    exit 1
fi

FSBL_BIN=$1
APP_BIN=$2
CHUNK_SIZE=229376

echo "--- Loading Config ---"
source stm32n6_config.sh

echo "--- Signing Binaries ---"
$SIGN -bin $FSBL_BIN -nk -of 0x80000000 -t FSBL -o build/FSBL_SIGNED.bin -hv 2.1 -align
$SIGN -bin $APP_BIN -nk -of 0x80000000 -t APP -o build/APP_SIGNED.bin -hv 2.1 -align

echo "--- Chunking Binaries ---"
rm -rf build/chunks
mkdir -p build/chunks
split -b $CHUNK_SIZE build/FSBL_SIGNED.bin build/chunks/f_
split -b $CHUNK_SIZE build/APP_SIGNED.bin build/chunks/a_
for f in build/chunks/*; do mv "$f" "${f}.bin"; done

echo "--- Flashing and Verifying ---"
$PROG -c port=SWD -el $EL -e all

echo "Flashing FSBL chunks..."
ADDR=$((0x70000000))
for f in build/chunks/f_*.bin; do
    printf "Flashing %s at 0x%X\n" "$f" $ADDR
    $PROG -c port=SWD -el $EL -d "$f" $(printf "0x%X" $ADDR) -v
    if [ $? -ne 0 ]; then echo "Verification failed for $f"; exit 1; fi
    ADDR=$((ADDR + CHUNK_SIZE))
done

echo "Flashing APP chunks..."
ADDR=$((0x70100000))
for f in build/chunks/a_*.bin; do
    printf "Flashing %s at 0x%X\n" "$f" $ADDR
    $PROG -c port=SWD -el $EL -d "$f" $(printf "0x%X" $ADDR) -v
    if [ $? -ne 0 ]; then echo "Verification failed for $f"; exit 1; fi
    ADDR=$((ADDR + CHUNK_SIZE))
done

echo "--- Verifying Header at 0x70000000 ---"
$PROG -c port=SWD -el $EL -r8 0x70000000 16

echo "--- Done! ---"
