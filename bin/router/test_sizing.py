"""What a request costs in tokens, its pictures too."""
import base64
import json
import os
import struct
import unittest
import zlib

import router
from router.testing import SANDBOX


def png(width, height, weigh=0):
    """A real png of a given size. Only the header is read, so the pixels are
    blank; `weigh` pads the file out to the bulk a photograph would have."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pad = chunk(b"tEXt", b"pad\x00" + os.urandom(weigh)) if weigh else b""
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + pad
            + chunk(b"IDAT", zlib.compress(b"\x00" * height)) + chunk(b"IEND", b""))


def openai_body(*images, text="hello"):
    content = [{"type": "text", "text": text}]
    for raw in images:
        url = "data:image/png;base64," + base64.b64encode(raw).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    return json.dumps({"messages": [{"role": "user", "content": content}]}).encode()


class WhatAnImageCosts(unittest.TestCase):
    """A picture is charged by the area the vision encoder sees, not by the
    length of its base64. The two differ by a factor of a hundred or more, and
    counting the base64 refused a screenshot that fits with room to spare."""

    def most(self):
        align = router.VISION["patch_size"] * router.VISION["n_merge"]
        return router.VISION["image_max_pixels"] // (align * align)

    def estimate(self, body):
        return router.token_estimate(body, router.fields_of(body))

    def test_a_picture_costs_what_the_backend_charged_for_it(self):
        """A 240x120 png measured n_tokens_batch = 32 on cpu0_0."""
        self.assertEqual(router.image_tokens(
            base64.b64encode(png(240, 120)).decode()), 32)

    def test_a_screenshot_costs_its_aligned_squares(self):
        self.assertEqual(router.image_tokens(
            base64.b64encode(png(1280, 800)).decode()), 40 * 25)

    def test_a_tiny_picture_is_pushed_up_to_the_smallest_the_encoder_takes(self):
        square = (router.VISION["patch_size"] * router.VISION["n_merge"]) ** 2
        self.assertGreaterEqual(
            router.image_tokens(base64.b64encode(png(8, 8)).decode()) * square,
            router.VISION["image_min_pixels"])

    def test_a_huge_picture_is_capped(self):
        self.assertLessEqual(
            router.image_tokens(base64.b64encode(png(8000, 8000)).decode()),
            self.most())

    def test_a_header_it_cannot_read_costs_the_most_a_picture_can(self):
        """Never let a format we cannot measure in under its real weight."""
        self.assertEqual(router.image_tokens(
            base64.b64encode(b"not a picture at all").decode()), self.most())

    def test_it_charges_by_the_geometry_it_is_given(self):
        """A backend on another mmproj has another patch size, and the same
        picture costs a different number of tokens there."""
        picture = base64.b64encode(png(240, 120)).decode()
        coarse = dict(router.VISION, patch_size=32)
        self.assertEqual(router.image_tokens(picture, coarse), 4 * 2)

    def test_a_screenshot_fits_where_its_base64_would_not(self):
        """Half a megabyte of png is 166,000 tokens of base64 and 1000 of
        picture. The largest backend holds 150,016, so counting the base64
        refused a screenshot that fits with room to spare."""
        body = openai_body(png(1280, 800, weigh=500000))
        self.assertGreater(len(body) / SANDBOX.tuning.chars_per_tok, 150016)
        self.assertLess(self.estimate(body), 150016)

    def test_each_picture_is_counted_once(self):
        """The url sits inside an image_url that the walk also descends into,
        so a careless walk charges twice for one picture."""
        body = openai_body(png(1280, 800), png(1280, 800))
        self.assertEqual(len(router.images_in(router.fields_of(body))), 2)
        self.assertEqual(sum(router.image_tokens(p)
                             for p in router.images_in(router.fields_of(body))), 2000)

    def test_it_reads_the_shape_claude_code_sends(self):
        body = json.dumps({"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png",
                                         "data": base64.b64encode(
                                             png(240, 120)).decode()}}]}]}).encode()
        self.assertEqual(self.estimate(body) - SANDBOX.tuning.reply_tokens - 32,
                         int((len(body) - len(base64.b64encode(png(240, 120))))
                             / SANDBOX.tuning.chars_per_tok))

    def test_a_request_with_no_picture_is_still_its_length(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        self.assertEqual(self.estimate(body),
                         int(len(body) / SANDBOX.tuning.chars_per_tok) + SANDBOX.tuning.reply_tokens)

    def test_a_mixed_fleet_charges_the_dearest_geometry(self):
        """Any backend may serve the request, so the dearest encoder's count
        is the one that cannot refuse it."""
        body = openai_body(png(240, 120))
        picture = base64.b64encode(png(240, 120)).decode()
        fine = dict(router.VISION)
        dense = dict(router.VISION, patch_size=8)
        self.assertEqual(router.image_tokens(picture, fine), 32)
        self.assertEqual(router.image_tokens(picture, dense), 15 * 8)
        fields = router.fields_of(body)
        self.assertEqual(router.request_cost(body, fields, [fine, dense])[2],
                         15 * 8,
                         "the fleet's dearest encoder, not the first one read")
        self.assertEqual(router.request_cost(body, fields, fine)[2], 32,
                         "a lone geometry is still a geometry")

    def test_a_body_that_is_not_json_is_still_its_length(self):
        self.assertEqual(self.estimate(b"<not json>"),
                         int(10 / SANDBOX.tuning.chars_per_tok) + SANDBOX.tuning.reply_tokens)
