# Build from an activated Cocoa environment. Only the table builder needs
# OpenMP. The Python module does not link a survey likelihood.
PYTHON ?= $(ROOTDIR)/.local/bin/python
CC := $(or $(C_COMPILER),$(CC))
CXX := $(or $(CXX_COMPILER),$(CXX))
EXT := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
ifeq ($(strip $(EXT)),)
$(error Cannot find the Python extension suffix. Check PYTHON in the Cocoa environment)
endif
MODULE := _native$(EXT)
# A different Python ABI needs a new binding object even if the C source
# is up to date.
BINDING := interface$(EXT:.so=.o)
INCLUDES := -I../.. -I$(ROOTDIR)/external_modules/code -I$(ROOTDIR)/external_modules/code/simde \
            -I$(ROOTDIR)/.local/include -I$(CONDA_PREFIX)/include
OPT := -O3 -march=native -fPIC -MMD -MP
# In squeezed triangles the two large sides nearly coincide. Contraction
# in one effective power changes the small difference between those legs.
FP := -fno-fast-math -fno-associative-math -frounding-math -ftrapping-math -ffp-contract=off
LIBDIR := -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
LINK := -shared
ifeq ($(shell uname -s),Darwin)
LINK := -bundle -undefined dynamic_lookup
endif

.PHONY: all clean
all: $(MODULE)

$(MODULE): $(BINDING) bihalofit_table.o
	$(CXX) $(filter-out $(LIBDIR),$(LDFLAGS)) $(LINK) -fopenmp $(LIBDIR) -o $@ $^ -lm

$(BINDING): interface.cpp bihalofit_table.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPT) -std=c++20 -fvisibility=hidden $(shell $(PYTHON) -m pybind11 --includes) -c $< -o $@

bihalofit_table.o: bihalofit_table.c bihalofit_table.h Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPT) $(FP) -std=gnu99 -fopenmp $(INCLUDES) -c $< -o $@

-include $(BINDING:.o=.d) bihalofit_table.d

clean:
	$(RM) interface.*.o interface.*.d bihalofit_table.o bihalofit_table.d _native*.so
