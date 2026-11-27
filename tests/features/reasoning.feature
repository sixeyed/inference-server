Feature: Switching reasoning by hand
  qwen3.8 reasons on demand: off, until the conversation ends on the same tool
  call twice in a row. A loop that never repeats back to back - a cycle of
  edits that add debug lines, run the script, take them out and run it again -
  never trips that check. Seen live: 29 laps, 50 minutes.

  So the Config page has a switch that overrides it. Stop the session, switch
  reasoning on, resume, and switch back to auto once the agent is moving.

  Background:
    Given "qwen3.8" is loaded

  Scenario: by default an ordinary turn goes without reasoning
    When a client sends an ordinary agent turn
    Then the upstream was told not to think

  Scenario: switched on from the config page, every turn reasons
    When the config page switches reasoning "on"
    And a client sends an ordinary agent turn
    Then the upstream was left to think
    And the trace records that the switch decided
    And the settings report reasoning "on"
    And a reasoning event was recorded

  Scenario: back to auto, the model decides again
    Given the config page switches reasoning "on"
    When the config page switches reasoning "auto"
    And a client sends an ordinary agent turn
    Then the upstream was told not to think
