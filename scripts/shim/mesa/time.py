from collections import OrderedDict


class BaseScheduler:
    def __init__(self, model):
        self.model = model
        self.steps = 0
        self.time = 0
        self._agents = OrderedDict()

    def add(self, agent):
        self._agents[agent.unique_id] = agent

    def remove(self, agent):
        self._agents.pop(agent.unique_id, None)

    def step(self):
        for agent in self.agent_buffer(shuffled=False):
            agent.step()
        self.steps += 1
        self.time += 1

    def get_agent_count(self):
        return len(self._agents)

    @property
    def agents(self):
        return list(self._agents.values())

    def agent_buffer(self, shuffled=False):
        agent_keys = list(self._agents.keys())
        if shuffled:
            self.model.random.shuffle(agent_keys)
        for key in agent_keys:
            if key in self._agents:
                yield self._agents[key]


class RandomActivation(BaseScheduler):
    def step(self):
        for agent in self.agent_buffer(shuffled=True):
            agent.step()
        self.steps += 1
        self.time += 1


class SimultaneousActivation(BaseScheduler):
    def step(self):
        agent_keys = list(self._agents.keys())
        for k in agent_keys:
            self._agents[k].step()
        for k in agent_keys:
            if k in self._agents:
                self._agents[k].advance()
        self.steps += 1
        self.time += 1
