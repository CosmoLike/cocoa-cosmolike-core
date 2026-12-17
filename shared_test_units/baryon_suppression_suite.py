"""External baryon-suppression provider check for EMUL2 likelihoods."""

def check_external_baryon_suppression(
    ci, yaml_path, likelihood_name, make_model, stop_at_error=False
):
    """Check a cosmic-shear likelihood with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood.

        A minimal Cobaya theory block. Cobaya calls must_provide with what
        the likelihood requests (here the z and k nodes of the table),
        get_can_provide to learn what the block supplies, and calculate at
        every new point. params declares the block's one input parameter,
        feedback_factor, which Cobaya passes to calculate.
        """

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state.

            Arguments:
              state              = Cobaya's dictionary of results for this
                                   point; the table goes into
                                   state["baryon_suppression"].
              want_derived       = Cobaya's request for derived parameters;
                                   this block has none.
              params_values_dict = the input parameters, collected by
                                   ** into a dictionary; feedback_factor
                                   sets the table.

            Side effects:
              state["baryon_suppression"] = {z node: ratio at the k nodes}.
            """
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            # factor 1 gives exactly one (no feedback); any other factor a
            # ratio that varies with z and k, so a table read at the wrong
            # node gives a wrong expected value below
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    # the baseline copy (or the --yamls file), never the user's example
    info = yaml_load_file(str(yaml_path))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    if stop_at_error:
        info["stop_at_error"] = True
    info["likelihood"][likelihood_name]["external_baryon_suppression"] = True
    # "external" lets Cobaya take the class itself instead of a module name
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with make_model(info) as model:
        assert "camb" not in model.theory
        likelihood = model.likelihood[likelihood_name]
        grid = likelihood.get_requirements()["baryon_suppression"]
        # Any interior node serves. With the default grids of this yaml
        # (accuracyboost 1, refinements 1) the node is z = 25/35 ~ 0.71 and
        # log10(k Mpc) ~ -0.39, k ~ 0.41/Mpc: a mildly nonlinear scale
        # inside the range cosmic shear probes.
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        assert np.isfinite(unity.logpost)
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        assert np.isfinite(suppressed.logpost)
        assert ci.p_lin(k=k, a=a) == linear
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        assert scaled_power != nonlinear
        assert not np.array_equal(suppressed.loglikes, unity.loglikes)

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        assert ci.Pdelta(k=k, a=a) == scaled_power

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        assert ci.Pdelta(k=k, a=a) == nonlinear
