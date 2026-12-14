# Reaper 1.0.0 Build Makefile (Linux / macOS / Termux)
CXX      ?= g++
CXXFLAGS := -O3 -std=c++17 -pthread -Wall -Wextra -fno-exceptions
SRCS     := $(wildcard src/*.cpp)
TARGET   := reaper

all:
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

native:
	$(CXX) $(CXXFLAGS) -march=native $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
