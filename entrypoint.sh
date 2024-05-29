#!/bin/sh

dir = dirname $0

$dir/upscale.py "$*" /input /output
$dir/interrogate.py "$*" /output
