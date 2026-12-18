# SPDX-License-Identifier: Unlicense
#
# Build the sam3cl examples against the installed library
# (lib and libsam3cl-dev), or against a build tree with
#   make PKG_CONFIG_PATH=../build
# The Python example needs no build: python3 ctypes_info.py

CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
PKG_CONFIG ?= pkg-config
LIBCFLAGS := $(shell $(PKG_CONFIG) --cflags sam3cl)
LIBS := $(shell $(PKG_CONFIG) --libs sam3cl)

PROGRAMS = context_info

all: $(PROGRAMS)

%: %.c
	$(CC) $(CFLAGS) $(LIBCFLAGS) -o $@ $< $(LIBS)

clean:
	rm -f $(PROGRAMS)

.PHONY: all clean
