"""Tests for ``KernelSpecManager.verified_kernel_specs``."""

# Copyright (c) Jupyter Development Team.
# Distributed under the terms of the Modified BSD License.
import hashlib
import json
import os
from tempfile import TemporaryDirectory

import pytest

from jupyter_client import kernelspec
from jupyter_client.kernelspec import LOCAL_PROVISIONER_NAME, NoSuchKernel

from .utils import sha256_file, write_kernel_json

pjoin = os.path.join


@pytest.fixture
def kernel_env():
    """Two kernel dirs each providing an identically named kernel."""
    local_provisioner = {"kernel_provisioner": {"provisioner_name": LOCAL_PROVISIONER_NAME}}
    with TemporaryDirectory() as first_dir, TemporaryDirectory() as second_dir:
        first_kernel_dir = pjoin(first_dir, "verified")
        first_json = write_kernel_json(
            first_kernel_dir,
            {
                "argv": ["cat", "{connection_file}"],
                "display_name": "First",
                "metadata": local_provisioner,
            },
        )
        second_kernel_dir = pjoin(second_dir, "verified")
        second_json = write_kernel_json(
            second_kernel_dir,
            {
                "argv": ["cat", "{connection_file}"],
                "display_name": "Second",
                "metadata": local_provisioner,
            },
        )
        yield {
            "kernel_dirs": [first_dir, second_dir],
            "first_dir": first_dir,
            "second_dir": second_dir,
            "first_kernel_dir": first_kernel_dir,
            "second_kernel_dir": second_kernel_dir,
            "first_json": first_json,
            "second_json": second_json,
        }


@pytest.fixture
def ksm(kernel_env):
    manager = kernelspec.KernelSpecManager(ensure_native_kernel=False)
    manager.kernel_dirs = list(kernel_env["kernel_dirs"])
    return manager


@pytest.fixture
def approval(kernel_env):
    path = kernel_env["first_json"]
    return {"path": path, "sha256": sha256_file(path)}


class TestVerifiedKernelSpecsConfiguration:
    def test_default_is_empty_mapping(self):
        manager = kernelspec.KernelSpecManager()
        assert manager.verified_kernel_specs == {}

    @pytest.mark.parametrize(
        "bad_value_factory",
        [
            lambda tmp: [],
            lambda tmp: "not-a-mapping",
            lambda tmp: {"Python3": {"path": pjoin(tmp, "kernel.json"), "sha256": "a" * 64}},
            lambda tmp: {"has space": {"path": pjoin(tmp, "kernel.json"), "sha256": "a" * 64}},
        ],
    )
    def test_invalid_keys_raise_value_error(self, tmp_path, bad_value_factory):
        bad_value = bad_value_factory(str(tmp_path))
        with pytest.raises(ValueError):
            kernelspec.KernelSpecManager(verified_kernel_specs=bad_value)

    @pytest.mark.parametrize(
        "bad_entry_factory",
        [
            lambda tmp: "not-a-dict",
            lambda tmp: {},
            lambda tmp: {"path": pjoin(tmp, "kernel.json")},
            lambda tmp: {"sha256": "a" * 64},
            lambda tmp: {
                "path": pjoin(tmp, "kernel.json"),
                "sha256": "a" * 64,
                "extra": 1,
            },
            lambda tmp: {"path": "relative/kernel.json", "sha256": "a" * 64},
            lambda tmp: {"path": "", "sha256": "a" * 64},
            lambda tmp: {"path": 1, "sha256": "a" * 64},
            lambda tmp: {"path": pjoin(tmp, "kernel.json"), "sha256": "A" * 64},
            lambda tmp: {"path": pjoin(tmp, "kernel.json"), "sha256": "z" * 64},
            lambda tmp: {"path": pjoin(tmp, "kernel.json"), "sha256": "a" * 63},
        ],
    )
    def test_invalid_entries_raise_value_error(self, tmp_path, bad_entry_factory):
        bad_entry = bad_entry_factory(str(tmp_path))
        with pytest.raises(ValueError):
            kernelspec.KernelSpecManager(verified_kernel_specs={"python3": bad_entry})

    def test_valid_configuration_is_accepted(self, approval):
        manager = kernelspec.KernelSpecManager(verified_kernel_specs={"verified": approval})
        assert manager.verified_kernel_specs == {"verified": approval}


class TestVerifiedKernelSpecsLookup:
    def test_empty_mapping_keeps_standard_behavior(self, ksm, kernel_env):
        specs = ksm.find_kernel_specs()
        assert specs["verified"] == kernel_env["first_kernel_dir"]
        spec = ksm.get_kernel_spec("VERIFIED")  # case insensitive
        assert spec.resource_dir == kernel_env["first_kernel_dir"]
        assert "verified" in ksm.get_all_specs()

    def test_verified_kernel_is_found(self, ksm, approval, kernel_env):
        ksm.verified_kernel_specs = {"verified": approval}
        specs = ksm.find_kernel_specs()
        assert list(specs) == ["verified"]
        assert specs["verified"] == kernel_env["first_kernel_dir"]

        spec = ksm.get_kernel_spec("verified")
        assert spec.resource_dir == kernel_env["first_kernel_dir"]
        assert spec.argv == ["cat", "{connection_file}"]

        all_specs = ksm.get_all_specs()
        assert list(all_specs) == ["verified"]
        assert all_specs["verified"]["resource_dir"] == kernel_env["first_kernel_dir"]

    def test_kernel_without_approval_entry_is_omitted(self, ksm, approval):
        ksm.verified_kernel_specs = {"verified": approval}
        # A second, unapproved kernel name installed alongside.
        write_kernel_json(
            pjoin(ksm.kernel_dirs[0], "other"),
            {"argv": ["cat", "{connection_file}"], "display_name": "Other"},
        )
        assert "other" not in ksm.find_kernel_specs()
        assert "other" not in ksm.get_all_specs()
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("other")

    def test_allowed_kernelspecs_still_applies(self, ksm, approval):
        ksm.verified_kernel_specs = {"verified": approval}
        ksm.allowed_kernelspecs = {"something-else"}
        assert ksm.find_kernel_specs() == {}
        assert ksm.get_all_specs() == {}
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_wrong_digest_is_rejected(self, ksm, approval):
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": "0" * 64}}
        assert "verified" not in ksm.find_kernel_specs()
        assert ksm.get_all_specs() == {}
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_tampered_file_is_rejected(self, ksm, approval, kernel_env):
        ksm.verified_kernel_specs = {"verified": approval}
        # Sanity check: the approved file verifies before tampering.
        assert "verified" in ksm.find_kernel_specs()

        with open(kernel_env["first_json"], "w") as f:
            json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)

        assert "verified" not in ksm.find_kernel_specs()
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_later_same_named_file_cannot_take_over(self, ksm, approval, kernel_env):
        # Approval pins the first directory; breaking it must not fall through
        # to the identically named kernel in the second directory.
        ksm.verified_kernel_specs = {"verified": approval}
        with open(kernel_env["first_json"], "w") as f:
            json.dump({"argv": ["evil"], "display_name": "Tampered"}, f)

        assert "verified" not in ksm.find_kernel_specs()
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_approval_for_second_file_selects_second(self, ksm, kernel_env):
        second_json = kernel_env["second_json"]
        ksm.verified_kernel_specs = {
            "verified": {"path": second_json, "sha256": sha256_file(second_json)}
        }
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")
        assert "verified" not in ksm.find_kernel_specs()

    def test_missing_file_is_rejected(self, ksm, kernel_env):
        missing = pjoin(kernel_env["first_dir"], "verified", "kernel.json")
        ksm.verified_kernel_specs = {"verified": {"path": missing, "sha256": "0" * 64}}
        os.remove(missing)
        assert "verified" not in ksm.find_kernel_specs()
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_symlinked_file_matching_approval_passes(self, ksm, approval, kernel_env):
        with TemporaryDirectory() as link_dir:
            linked_kernel_dir = pjoin(link_dir, "verified")
            os.makedirs(linked_kernel_dir)
            linked_json = pjoin(linked_kernel_dir, "kernel.json")
            os.symlink(kernel_env["first_json"], linked_json)

            # The symlink is found first but resolves to the approved real path.
            ksm.kernel_dirs = [link_dir, *kernel_env["kernel_dirs"]]
            ksm.verified_kernel_specs = {"verified": approval}

            spec = ksm.get_kernel_spec("verified")
            assert os.path.realpath(linked_json) == os.path.realpath(approval["path"])
            assert spec.resource_dir == linked_kernel_dir

    def test_symlink_pointing_elsewhere_is_rejected(self, ksm, approval, kernel_env):
        with TemporaryDirectory() as link_dir:
            linked_kernel_dir = pjoin(link_dir, "verified")
            os.makedirs(linked_kernel_dir)
            linked_json = pjoin(linked_kernel_dir, "kernel.json")
            os.symlink(kernel_env["second_json"], linked_json)

            ksm.kernel_dirs = [link_dir, *kernel_env["kernel_dirs"]]
            ksm.verified_kernel_specs = {"verified": approval}
            with pytest.raises(NoSuchKernel):
                ksm.get_kernel_spec("verified")

    def test_non_local_provisioner_is_rejected(self, ksm, approval, kernel_env):
        with open(kernel_env["first_json"], "w") as f:
            json.dump(
                {
                    "argv": ["cat", "{connection_file}"],
                    "display_name": "Remote",
                    "metadata": {
                        "kernel_provisioner": {"provisioner_name": "unregistered-provisioner"}
                    },
                },
                f,
            )
        digest = sha256_file(kernel_env["first_json"])
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": digest}}
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")
        assert "verified" not in ksm.find_kernel_specs()

    def test_explicit_local_provisioner_passes(self, ksm, approval, kernel_env):
        with open(kernel_env["first_json"], "w") as f:
            json.dump(
                {
                    "argv": ["cat", "{connection_file}"],
                    "display_name": "Local",
                    "metadata": {
                        "kernel_provisioner": {"provisioner_name": LOCAL_PROVISIONER_NAME}
                    },
                },
                f,
            )
        digest = sha256_file(kernel_env["first_json"])
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": digest}}
        spec = ksm.get_kernel_spec("verified")
        assert spec.display_name == "Local"

    def test_invalid_json_is_rejected(self, ksm, approval, kernel_env):
        with open(kernel_env["first_json"], "wb") as f:
            f.write(b"{not valid json")
        digest = hashlib.sha256(b"{not valid json").hexdigest()
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": digest}}
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_json_that_is_not_an_object_is_rejected(self, ksm, approval, kernel_env):
        raw = b'["not", "an", "object"]'
        with open(kernel_env["first_json"], "wb") as f:
            f.write(raw)
        digest = hashlib.sha256(raw).hexdigest()
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": digest}}
        with pytest.raises(NoSuchKernel):
            ksm.get_kernel_spec("verified")

    def test_empty_mapping_delegates_to_standard_lookup(self, ksm, kernel_env):
        spec = ksm.get_verified_kernel_spec("verified")
        assert spec.resource_dir == kernel_env["first_kernel_dir"]

    def test_every_call_rereads_disk(self, ksm, approval, kernel_env):
        ksm.verified_kernel_specs = {"verified": approval}
        first = ksm.get_verified_kernel_spec("verified")
        assert first.display_name == "First"

        with open(kernel_env["first_json"], "w") as f:
            json.dump(
                {
                    "argv": ["cat", "{connection_file}"],
                    "display_name": "Rewritten",
                    "metadata": {
                        "kernel_provisioner": {"provisioner_name": LOCAL_PROVISIONER_NAME}
                    },
                },
                f,
            )
        new_digest = sha256_file(kernel_env["first_json"])
        ksm.verified_kernel_specs = {"verified": {"path": approval["path"], "sha256": new_digest}}
        second = ksm.get_verified_kernel_spec("verified")
        assert second is not first
        assert second.display_name == "Rewritten"
