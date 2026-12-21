# Build from an activated Cocoa environment. Only the table builder needs
# OpenMP. The Python module does not link a survey likelihood.
# Follow the theory link back to the installed core before walking up.
ROOTDIR ?= $(realpath ../../../../..)
PYTHON ?= $(ROOTDIR)/.local/bin/python
CC := $(or $(C_COMPILER),$(CC))
CXX := $(or $(CXX_COMPILER),$(CXX))
ifneq ($(MAKECMDGOALS),clean)
EXT := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '')")
ifeq ($(strip $(EXT)),)
$(error Cannot find the Python extension suffix. Check PYTHON in the Cocoa environment)
endif
MODULE := _native$(EXT)
# A different Python ABI needs a new binding object even if the C source
# is up to date.
BINDING := interface$(EXT:.so=.o)
else
MODULE := _native.so
BINDING := interface.o
endif
INCLUDES := -I../.. -I$(ROOTDIR)/external_modules/code -I$(ROOTDIR)/external_modules/code/simde \
            -I$(ROOTDIR)/.local/include
LIBDIR :=
ifneq ($(strip $(CONDA_PREFIX)),)
INCLUDES += -I$(CONDA_PREFIX)/include
LIBDIR += -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
endif
ifneq ($(strip $(GLOBAL_PACKAGES_INCLUDE)),)
INCLUDES += $(filter-out -I$(CONDA_PREFIX)/include,-I$(GLOBAL_PACKAGES_INCLUDE))
endif
# Cocoa's Conda setup can export the same directory under both names.
ifneq ($(strip $(GLOBAL_PACKAGES_LIB)),)
ifneq ($(strip $(GLOBAL_PACKAGES_LIB)),$(CONDA_PREFIX)/lib)
LIBDIR += -L$(GLOBAL_PACKAGES_LIB) -Wl,-rpath,$(GLOBAL_PACKAGES_LIB)
endif
endif
ifneq ($(MAKECMDGOALS),clean)
PYBIND_INCLUDES := $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null)
ifeq ($(strip $(PYBIND_INCLUDES)),)
$(error Cannot find pybind11 headers. Check PYTHON in the Cocoa environment)
endif
endif
OPT := -O3 -march=native -mtune=native -fPIC -MMD -MP
# In squeezed triangles the two large sides nearly coincide. Contraction
# in one effective power changes the small difference between those legs.
FP := -fno-fast-math -fno-associative-math -frounding-math -ftrapping-math -ffp-contract=off
LINK := -shared
ifeq ($(shell uname -s),Darwin)
LINK := -bundle -undefined dynamic_lookup
endif

.PHONY: all clean
all: $(MODULE)

$(MODULE): $(BINDING) bihalofit_table.o
	$(CXX) $(filter-out $(LIBDIR),$(LDFLAGS)) $(LINK) -fopenmp $(LIBDIR) -o $@ $^ -lm
	@$(RM) $^ $(BINDING:.o=.d) bihalofit_table.d

# Put the local build flags last so inherited optimization flags cannot
# relax the C kernel's rounding rules. PyMODINIT_FUNC explicitly exports
# PyInit__native even when the other C++ symbols have hidden visibility.
$(BINDING): interface.cpp bihalofit_table.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPT) -std=c++20 -fvisibility=hidden $(PYBIND_INCLUDES) -c $< -o $@

bihalofit_table.o: bihalofit_table.c bihalofit_table.h Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPT) $(FP) -std=gnu99 -fopenmp $(INCLUDES) -c $< -o $@

-include $(BINDING:.o=.d) bihalofit_table.d

clean:
	@$(RM) interface.o interface.d interface.*.o interface.*.d bihalofit_table.o bihalofit_table.d _native*.so
