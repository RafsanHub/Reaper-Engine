# Reaper 3.0 Apex V3 Build Makefile (Linux / macOS / Termux / Colab)
CXX      ?= g++
EMBED    := $(if $(wildcard reaper.rnue),-DREAPER_EMBEDDED_INCBIN -DREAPER_NET_PATH=reaper.rnue,)
BASEFLAG := -O3 -std=c++17 -pthread -Wall -Wextra -fno-exceptions -fno-rtti $(EMBED)
SRCS     := $(wildcard src/*.cpp)
TARGET   := reaper

all:
	$(CXX) $(BASEFLAG) $(SRCS) -o $(TARGET)

avx2:
	$(CXX) $(BASEFLAG) -mavx2 $(SRCS) -o $(TARGET)

native:
	$(CXX) $(BASEFLAG) -march=native $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
