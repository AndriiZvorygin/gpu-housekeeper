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

  def test_no_external_or_rehome(self):
    for key in ('localSummary', 'compactHistory'):
      job = {key: True, 'jobSpec': {key: True, 'payload': {'messages': self.messages}}, 'runtimeName':'glimmer'}
      self.assertTrue(protected(job))
      self.assertFalse(server.rehome_allowed(job, 'other'))
      self.assertFalse(server.commandcode_overflow_eligible(job))

  def test_largest_running_local_runtime(self):
    with patch.object(server, 'configured_peers', return_value={'large':'http://large'}), \
         patch.object(server, 'peer_request_json', return_value={'runtimes':[
           dict(runtimeName='glimmer', status='running', contextLength=524288, model='large'),
           dict(runtimeName='commandcode', status='running', contextLength=1000000, model='external')]}):
      self.assertEqual(server.summary_target({}, 'small'),
                       (524288, 'large', 'glimmer', 'large'))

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
    with patch.dict(server._JOBS, {}, clear=True), patch.dict(server._PROFILES, {}, clear=True), \
         patch.dict(server._JOB_STATUS_EVENTS, {}, clear=True), patch.dict(server._JOB_CANCEL_EVENTS, {}, clear=True), \
         patch.dict(server._JOB_REHOME_EVENTS, {}, clear=True), patch.object(server, 'persist_durable_job'), \
         patch.object(server, 'record_queue_transition'), patch.object(server, 'local_route_state', side_effect=local), \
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
        self.assertEqual(child['targetHostId'], 'small')
      self.assertEqual(calls[-1]['jobSpec']['payload']['messages'][-3:], self.messages[-3:])
      self.assertIn('decision kept', calls[-1]['jobSpec']['payload']['messages'][1]['content'])
