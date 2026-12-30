"""The model and the context size a client config offers (Models.client_model):
the default model's, with the last n_ctx its backends were known to have.
A model swapped off the card still has its size."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import router
from test_models import row


class ClientModel(unittest.TestCase):

    def models(self, table, default=None):
        self.root = Path(tempfile.mkdtemp(prefix="client-model-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        return router.build_models(table, {}, default, tuning=router.Tuning(),
                                   run=self.root, watch=False)

    def two(self):
        return self.models([row("a0", "alpha"), row("b0", "beta")], "alpha")

    def test_a_backend_that_is_up_gives_its_size(self):
        models = self.two()
        models.default_pool.backends[0].update(up=True, n_ctx=65536)
        self.assertEqual(models.client_model(), ("alpha", 65536))

    def test_a_backend_off_the_card_keeps_the_size_it_had(self):
        models = self.two()
        models.default_pool.backends[0].update(up=False, n_ctx=65536)
        models.pools["beta"].backends[0].update(up=True, n_ctx=32768)
        self.assertEqual(models.client_model(), ("alpha", 65536))

    def test_a_backend_never_seen_up_gives_the_size_its_log_says(self):
        models = self.two()
        (self.root / "a0.log").write_text("llama_context: n_ctx         = 98304\n")
        self.assertEqual(models.client_model(), ("alpha", 98304))

    def test_the_smallest_size_of_the_models_backends(self):
        models = self.models([row("a0", "alpha"), row("a1", "alpha")], "alpha")
        models.default_pool.backends[0].update(up=True, n_ctx=65536)
        (self.root / "a1.log").write_text("llama_context: n_ctx = 32768\n")
        self.assertEqual(models.client_model(), ("alpha", 32768))

    def test_nothing_known_offers_the_usual_size(self):
        self.assertEqual(self.two().client_model(), ("alpha", 150000))

    def test_one_unnamed_model_is_named_as_its_backend_said_last(self):
        models = self.models([row("solo")])
        models.default_pool.backends[0].update(up=False, n_ctx=65536,
                                               model="qwen-x")
        self.assertEqual(models.client_model(), ("qwen-x", 65536))


if __name__ == "__main__":
    unittest.main()
