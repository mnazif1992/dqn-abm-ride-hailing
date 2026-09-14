class DataCollector:
    def __init__(self, model_reporters=None, agent_reporters=None, tables=None):
        self.model_reporters = dict(model_reporters or {})
        self.agent_reporters = dict(agent_reporters or {})
        self.model_vars = {k: [] for k in self.model_reporters}
        self._agent_records = {}
        self.tables = {}

    def collect(self, model):
        for name, rep in self.model_reporters.items():
            self.model_vars[name].append(rep(model))

    def get_model_vars_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.model_vars)

    def get_agent_vars_dataframe(self):
        import pandas as pd
        return pd.DataFrame()
