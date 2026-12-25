import json
import unittest
from unittest.mock import patch
import server
from housekeeper_policy.compaction import split_history, compact, protected


class CompactionTests(unittest.TestCase):
  def setUp(self):
    self.messages = [dict(role='system', content='rules'), dict(role='user', content='old' * 40000),
                     dict(role='assistant', content='decision'), dict(role='user', content='continue'),
                     dict(role='assistant', tool_calls=[{'id':'a'}]), dict(role='tool', tool_call_id='a', content='ok')]

  def test_chunked_handoff(self):
    calls = []
    def summarize(payload):
      calls.append(payload)
      return 'decision kept'
    result = compact(self.messages, 16384, summarize)
    self.assertGreater(len(calls), 1)
    self.assertIn('decision kept', calls[1]['messages'][-1]['content'])
    self.assertEqual(result[0], self.messages[0])
    self.assertEqual(result[-3:], self.messages[-3:])
    self.assertIn('decision kept', result[1]['content'])
    self.assertEqual(len(self.messages), 6)
    for payload in calls:
      self.assertLess(server.estimated_prompt_tokens({'jobSpec': {'payload': payload}}), 16384)

  def test_incomplete_length_checkpoint_retries_smaller_fragment(self):
    attempted_sizes = []
    accepted_sizes = []
    def summarize(payload):
      content = payload['messages'][-1]['content']
      fragment = content.split('\nNext fragment:\n', 1)[1]
      attempted_sizes.append(len(fragment))
      if len(fragment) > 8000:
        raise server.compaction.IncompleteCheckpointError('length')
      accepted_sizes.append(len(fragment))
      return 'checkpoint'

    result = compact(self.messages, 16384, summarize)
    self.assertTrue(result[1]['content'].endswith('checkpoint'))
    self.assertGreater(len(attempted_sizes), len(accepted_sizes))
    self.assertGreater(max(attempted_sizes), 8000)
    self.assertLessEqual(max(accepted_sizes), 8000)

  def test_non_length_checkpoint_failure_is_not_retried(self):
    calls = []
    def summarize(payload):
      calls.append(payload)
      raise server.compaction.IncompleteCheckpointError('content_filter')

    with self.assertRaisesRegex(RuntimeError, 'finish_reason=content_filter'):
      compact(self.messages, 16384, summarize)
    self.assertEqual(len(calls), 1)

  def test_peg_native_tool_syntax_is_sanitized(self):
    messages = [
      dict(role='system', content='rules'),
      dict(role='assistant', content=' to=bash< |message|>{"command": "ls"}< |eot|>'),
      dict(role='user', content='continue'),
    ]
    calls = []
    def summarize(payload):
      calls.append(payload)
      return 'kept'
    compact(messages, 16384, summarize)
    self.assertTrue(calls)
    for payload in calls:
      text = json.dumps(payload)
      self.assertNotIn('|message|', text)
      self.assertNotIn('|eot|', text)
      self.assertNotIn('to=bash<', text)
      self.assertEqual(payload.get('temperature'), 0)
      self.assertEqual(payload.get('reasoning_effort'), 'low')
      self.assertEqual(payload.get('chat_template_kwargs'), {'reasoning_effort': 'low'})
      self.assertIn('tool-call syntax', payload['messages'][0]['content'])
    self.assertIn('tool-call <', calls[0]['messages'][-1]['content'])

  def test_no_lossy_fallback(self):
    self.assertIsNone(split_history(self.messages[:2]))
    self.messages[1]['content'] = [{'type':'image_url'}]
    self.assertIsNone(split_history(self.messages))

  def test_no_external_overflow_but_children_rehomeable(self):
    # Summary children are llm-pool work: rehomeable for timeliness, but
    # still never externally overflowed. The compactHistory parent stays
    # fully protected.
    child = {'jobSpec': {'localSummary': True, 'payload': {'messages': self.messages}},
             'runtimeName': 'llm'}
    parent = {'compactHistory': True,
              'jobSpec': {'payload': {'messages': self.messages}}, 'runtimeName': 'glimmer'}
    for job in (child, parent):
      self.assertTrue(protected(job))
      self.assertFalse(server.commandcode_overflow_eligible(job))
    self.assertTrue(server.rehome_allowed(child, 'other'))
    self.assertFalse(server.rehome_allowed(parent, 'other'))

  def test_largest_running_local_runtime(self):
    with patch.object(server, 'configured_peers', return_value={'large':'http://large'}), \
         patch.object(server, 'peer_request_json', return_value={'runtimes':[
           dict(runtimeName='glimmer', status='running', contextLength=524288, model='large'),
           dict(runtimeName='commandcode', status='running', contextLength=1000000, model='external')]}):
      self.assertEqual(server.summary_target({}, 'small'),
                       (524288, 'large', 'glimmer', 'large'))

  def test_idle_large_context_beats_busy_max_context(self):
    # The parent compaction job waits on its busy local Glimmer slot; summary
    # children must prefer the idle large-context peer instead of contending
    # for the exact slot the parent cannot get.
    def peer_snapshot(_url, _path, **_kwargs):
      return {'hostId': 'swac', 'queueDepth': 0, 'runtimes': [
        dict(runtimeName='glimmer', status='running', contextLength=524288,
             model='meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K'),
        dict(runtimeName='llama.cpp', status='running', contextLength=65536,
             model='jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF')]}
    with patch.object(server, 'configured_peers', return_value={'swac': 'http://swac:18886'}), \
         patch.object(server, 'peer_request_json', side_effect=peer_snapshot), \
         patch.object(server, 'queue_depth', return_value=1), \
         patch.object(server, 'list_runtime_statuses', return_value=[
           dict(runtimeName='glimmer', status='running', contextLength=524288,
                openaiModelId='meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K')]):
      self.assertEqual(server.summary_target({}, 'mriczo'),
                       (524288, 'swac', 'glimmer',
                        'meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K'))

  def test_busy_large_context_is_used_when_no_idle_target_exists(self):
    with patch.object(server, 'configured_peers', return_value={'large': 'http://large'}), \
         patch.object(server, 'peer_request_json', side_effect=lambda *a, **k: {'hostId': 'large', 'queueDepth': 0, 'runtimes': []}), \
         patch.object(server, 'list_runtime_statuses', return_value=[
           dict(runtimeName='glimmer', status='running', contextLength=524288,
                openaiModelId='meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K')]):
      self.assertEqual(server.summary_target({}, 'mriczo'),
                       (524288, 'mriczo', 'glimmer',
                        'meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K'))

  def test_summary_children_are_llm_pool_jobs(self):
    # Compaction children must be submitted through the llm pool so any idle
    # large-context runtime anywhere can take them, not pinned to one host's
    # concrete runtime. The capacity bound still comes from summary_target.
    job = {'executionHostId': 'small',
           'jobSpec': {'kind': 'llm-chat',
                       'payload': {'messages': [
                         dict(role='system', content='rules'),
                         dict(role='user', content='old decision'),
                         dict(role='user', content='continue')]}}}
    captured = []
    def submit(request, _registry, _host):
      captured.append(request)
      return {'accepted': True, 'remoteJobId': 'child-1', 'forwarded': False}
    with patch.object(server, 'summary_target', return_value=(32768, 'small', 'glimmer', 'glimmer')), \
         patch.object(server, 'submit_job', side_effect=submit), \
         patch.object(server, 'start_registered_job'), \
         patch.object(server, 'wait_job_status', return_value={
           'status': 'success',
           'result': {'choices': [{'finish_reason': 'stop', 'message': {'content': 'decision kept'}}]}}), \
         patch.object(server, 'local_route_state', return_value={'available': True}):
      result = server.compact_job(job, {}, __import__('threading').Event())
    self.assertTrue(captured)
    for request in captured:
      self.assertEqual(request['runtimeName'], 'llm')
      self.assertEqual(request['profileName'], 'llm')
      self.assertNotIn('targetHostId', request)
      self.assertEqual(request['jobSpec']['kind'], 'llm-chat')
      self.assertTrue(request['jobSpec']['localSummary'])
      self.assertEqual(request['jobSpec']['payload']['model'], 'llm')
      requirements = request['jobSpec']['poolRequirements']
      self.assertEqual(requirements['capabilities'], ['text'])
      self.assertGreaterEqual(requirements['contextLength'], 4096)
    self.assertIn('decision kept',
                  result['jobSpec']['payload']['messages'][1]['content'])

  def test_summary_child_is_rehomeable_but_parent_is_not(self):
    child = {'runtimeName': 'llm',
             'jobSpec': {'kind': 'llm-chat', 'localSummary': True,
                         'payload': {'messages': []}}}
    parent = {'compactHistory': True,
              'jobSpec': {'kind': 'llm-chat', 'payload': {'messages': []}}}
    self.assertTrue(server.rehome_allowed(child, 'other'))
    self.assertFalse(server.rehome_allowed(parent, 'other'))

  def test_admit_and_run_without_holding_parent_gate(self):
    registry = {'glimmer': {'runtimeName':'glimmer', 'defaultContextLength':32768}}
    request = {'runtimeName':'glimmer', 'profileName':'glimmer', 'targetHostId':'small',
               'handleId':'handoff', 'jobSpec': {'kind':'glimmer-chat', 'payload': {
                 'messages': self.messages, 'model':'glimmer', 'max_tokens':2048}}}
    calls = []
    def run(job, registry, **kwargs):
      calls.append(job)
      return {'choices':[{'finish_reason':'stop','message':{'content':'decision kept'}}]}
    def local(job, registry, host):
      block = server.context_capacity_block(server.estimated_prompt_tokens(job), 32768)
      return dict(hostId=host, available=not block, reason=block, runtimeName='glimmer')
    def pool_route(_payload, _job, _registry, host_id):
      return {'selected': {'hostId': host_id, 'runtimeName': 'glimmer',
                           'resolvedModel': 'glimmer', 'available': True,
                           'immediate': True, 'deviceId': 'gpu0'},
              'candidates': [], 'forwarded': False,
              'selectionPolicy': 'llm-pool', 'reason': 'pool candidate'}
    with patch.dict(server._JOBS, {}, clear=True), patch.dict(server._PROFILES, {}, clear=True), \
         patch.dict(server._JOB_STATUS_EVENTS, {}, clear=True), patch.dict(server._JOB_CANCEL_EVENTS, {}, clear=True), \
         patch.dict(server._JOB_REHOME_EVENTS, {}, clear=True), patch.object(server, 'persist_durable_job'), \
         patch.object(server, 'record_queue_transition'), patch.object(server, 'local_route_state', side_effect=local), \
         patch.object(server, 'select_llm_pool_route', side_effect=pool_route), \
         patch.object(server, 'execute_job', side_effect=run), patch.object(server, 'summary_target', return_value=(32768,'small','glimmer','glimmer')):
      response = server.submit_job(request, registry, 'small')
      self.assertTrue(response['accepted'], response)
      parent = response['remoteJobId']
      self.assertTrue(server._JOBS[parent]['compactHistory'])
      self.assertTrue(server.submit_job(request, registry, 'small')['replayed'])
      server.execute_registered_job(parent, registry)
      status = server.job_status(parent)
      self.assertEqual(status['status'], 'success', status)
      self.assertGreaterEqual(len(calls), 3)
      for child in calls[:-1]:
        self.assertTrue(child['jobSpec']['localSummary'])
        self.assertEqual(child.get('llmPoolAlias'), 'llm')
        self.assertFalse(child.get('targetHostId'))
      self.assertEqual(calls[-1]['jobSpec']['payload']['messages'][-3:], self.messages[-3:])
      self.assertIn('decision kept', calls[-1]['jobSpec']['payload']['messages'][1]['content'])
