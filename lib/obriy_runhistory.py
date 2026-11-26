"""Preserve configuration IDs when resuming a filtered SMAC history."""


def preserve_configuration_id_sequence(runhistory):
    """Allocate new IDs above all retained IDs, including when IDs have gaps.

    SMAC 2.3.1's loader initializes its ID counter from the configuration count,
    which can collide with a retained ID after quota failures are removed. Call
    this after facade construction (which loads the history), before ask/tell.
    """
    highest_id = max((runhistory.get_config_id(config)
                      for config in runhistory.get_configs()), default=0)
    # SMAC has no public setter for the counter used by RunHistory.add().
    runhistory._n_id = max(runhistory._n_id, highest_id)
