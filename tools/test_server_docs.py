import os
import unittest

import check_server_docs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


class ServerDocsTests(unittest.TestCase):
    def test_endpoint_matrix_matches_source_and_policy_links(self):
        self.assertEqual(check_server_docs.check(), [])
        docs = check_server_docs.documented_endpoints()
        for path in ('/health', '/v1/models', '/props', '/slots', '/tokenize',
                     '/models/status', '/models/unload',
                     '/v1/completions', '/completion', '/v1/chat/completions',
                     '/v1/messages', '/v1/messages/count_tokens'):
            self.assertIn(path, docs)
        server_docs = read('docs/server-api.md')
        self.assertIn('Graceful shutdown and model unload', server_docs)
        self.assertIn('SIGINT', server_docs)
        self.assertIn('Client setup (verified)', server_docs)

    def test_hub_docs_cross_link_license_and_publish_status(self):
        gdn_readme = read('hub/vein-gdn-rocm/README.md')
        gdn_card = read('hub/vein-gdn-rocm/CARD.md')
        q4_readme = read('hub/vein-q4-gemv/README.md')
        q4_card = read('hub/vein-q4-gemv/CARD.md')
        for text in (gdn_readme, gdn_card, q4_readme, q4_card):
            self.assertIn('../../LICENSE', text)
            self.assertIn('docs/hf-kernel-hub.md', text)
            self.assertIn('../vein-', text)
            self.assertIn('MIT', text)
        self.assertIn('not published', gdn_readme)
        self.assertIn('no upload', gdn_readme.lower())
        self.assertIn('not published', gdn_card)
        self.assertIn('not yet built or uploaded', q4_readme)
        self.assertIn('No upload', q4_readme)
        self.assertIn('Not yet built or uploaded', q4_card)
        hub = read('docs/hf-kernel-hub.md')
        self.assertIn('../hub/vein-gdn-rocm/README.md', hub)
        self.assertIn('../hub/vein-q4-gemv/README.md', hub)

    def test_readme_license_backlog_and_plan_status(self):
        readme = read('README.md')
        self.assertIn('[`LICENSE`](LICENSE)', readme)
        self.assertIn('MIT-licensed', readme)
        self.assertIn('No peer code is copied', readme)
        self.assertIn('docs/server-api.md#loopback-and-cors-policy', readme)
        backlog = read('BACKLOG.md')
        self.assertIn('Serving parity landed', backlog)
        self.assertIn('shared-prefix', backlog)
        self.assertIn('VEIN_PROMPT_CACHE_DIR', backlog)
        plans = read('plans/README.md')
        self.assertNotIn('Planning-time working-tree note', plans)
        self.assertIn('DONE (Batch 10/10)', plans)
        self.assertIn('Current commit:', plans)
        self.assertIn('branch `main`', plans)


if __name__ == '__main__':
    unittest.main()
