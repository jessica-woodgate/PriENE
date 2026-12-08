from .n_network import NNetwork
from src.exceptions import CheckpointNotFoundException
from src.exceptions import CheckpointMismatchException
from src.checkpoints import recorded_agent_types
from src.training_config import DEFAULT as DEFAULT_TRAINING_CONFIG
import numpy as np
import os
import tensorflow as tf
import keras
from keras import losses

class DQN:
    """
    DQN handles network training, choosing actions, prediction
    Instance variables:
        gamma -- discount factor of future rewards
        lr -- learning rate
        batch_size -- size of batch of experiences for training
        hidden_units -- number of hidden units in networks
        n_features -- number of input features for network (length of observation)
        actions -- possible actions
        n_actions -- number of possible actions (output of network)
        training -- boolean for training (learning) or testing (no learning)
        checkpoint_path -- name of path to save and load model; a new network is created to train, unless continuing a training run
        experience -- buffer for experience history; shared or individual
        min_experiences -- minimum number of experiences before learning can happen
        max_experiences -- maximum size of experience replay buffer
        optimiser -- learning optimiser
        delta -- parameter for Huber loss
        action_mask -- boolean per action, False for actions never to be chosen (not explored, not chosen greedily, and left out of the
            best next action in learning targets), or None to allow every action; the network keeps an output for every action either way
        compiled -- whether train runs as one compiled TensorFlow graph (about 13 times faster; the same algorithm and the same random draws,
            but floating point results can differ in the last bits from the eager version, so the harvest scenarios keep the eager one)
    """
    def __init__(self,actions,n_features,training,checkpoint_path=None,shared_replay_buffer=None,continuing=False,action_mask=None,compiled=False,training_config=None,
                 weight_seeds=None,exploration_rng=None,replay_rng=None):
        #training_config: the learning parameters (src/training_config.py); None uses the harvest scenarios' values
        #weight_seeds: one seed per layer for a new network's initial weights; exploration_rng, replay_rng: the generators exploration
        #and replay sampling draw from (the agent's streams, src/seeding.py); None for unseeded ones
        config = training_config or DEFAULT_TRAINING_CONFIG
        self.exploration_rng = exploration_rng if exploration_rng is not None else np.random.default_rng()
        self.replay_rng = replay_rng if replay_rng is not None else np.random.default_rng()
        self.action_mask = None if action_mask is None else np.asarray(action_mask, dtype=bool)
        #action types (lists of action indices) a random action is drawn by: a type, then an action of it (a sanction calibration's
        #random society, docs/sanction_calibration_plan.md §2.5); None: any action, as always
        self.action_groups = None
        self.compiled = compiled
        self._compiled_steps = {}
        self._compiled_predict = None
        self._compiled_gradient_step = None
        self.gamma = config.gamma
        self.lr = config.learning_rate
        self.batch_size = config.batch_size
        self.hidden_units = config.hidden_units
        self.n_features = n_features
        self.actions = actions
        self.n_actions = len(actions)
        self.training = training
        self.checkpoint_path = checkpoint_path
        if shared_replay_buffer == None:
            self.experience = {"s": [], "a": [], "r": [], "s_": [], "done": []} #experience replay buffer
        else:
            self.experience = shared_replay_buffer
        self.min_experiences = config.min_experiences
        self.max_experiences = config.max_experiences
        self.optimiser = keras.optimizers.Adam(learning_rate=self.lr)
        self.delta = config.huber_delta
        if self.training and not continuing:
            self.dqn = NNetwork(self.n_actions,self.n_features,self.hidden_units,kernel_seeds=weight_seeds)
        else:
            self.dqn = self._load(self.checkpoint_path)

    def _load(self, checkpoint_path):
        """
        Load a saved network, checking it has this agent's input and output sizes (they depend only on the number of agents)
        """
        if not os.path.exists(checkpoint_path):
            #<society folder>/<agent type>/agent_<id>/<network>.keras; agents trained together in a mixed society record their types there
            society_path = os.path.dirname(os.path.dirname(os.path.dirname(checkpoint_path)))
            raise CheckpointNotFoundException(checkpoint_path, recorded_agent_types(society_path+"/"))
        dqn = keras.models.load_model(checkpoint_path,compile=True, custom_objects={"NNetwork": NNetwork})
        if tuple(dqn.n_features) != tuple(self.n_features) or dqn.n_actions != self.n_actions:
            raise CheckpointMismatchException(checkpoint_path, self.n_features[0], self.n_actions, tuple(dqn.n_features)[0], dqn.n_actions)
        return dqn
    
    def train(self, TargetNet):
        """
        Train takes a batch of random experiences, predicts Q values for them using target network, and computes loss
        """
        if len(self.experience['s']) < self.min_experiences:
            return 0
        #get a batch of experiences
        ids = self.replay_rng.integers(low=0, high=len(self.experience["s"]), size=self.batch_size)
        states = np.asarray([self.experience['s'][i] for i in ids])
        actions = np.asarray([self.experience['a'][i] for i in ids])
        rewards = np.asarray([self.experience['r'][i] for i in ids])
        states_next = np.asarray([self.experience['s_'][i] for i in ids])
        dones = np.asarray([self.experience['done'][i] for i in ids])
        if self.compiled:
            return self._compiled_step(TargetNet)(states.astype("float32"), actions, rewards.astype("float32"), states_next.astype("float32"), dones)
        #predict q value using target net
        if self.action_mask is None:
            value_next = np.max(TargetNet.predict(states_next), axis=1)
        else:
            value_next = np.max(self._masked(TargetNet.predict(states_next)), axis=1)
        #where done, actual value is reward; if not done, actual value is discounted rewards
        actual_values = np.where(dones, rewards, rewards+self.gamma*value_next)
        if self.action_mask is None:
            #the same gradient step as below, as one compiled graph
            return self._gradient_step()(states.astype("float32"), actions.astype(np.int64), np.asarray(actual_values, dtype=np.float64))

        #gradient tape uses automatic differentiation to compute gradients of loss and records operations for back prop
        with tf.GradientTape() as tape:
            #one hot to select the action which was chosen; find predicted q value; reduce to tensor of the batch size
            one_hot = tf.one_hot(actions, self.n_actions)
            #the network called eagerly (not predict's compiled graph), as gradients are taken through it
            selected_action_values = tf.math.reduce_sum(self.dqn(np.atleast_2d(states.astype('float32'))) * one_hot, axis=1) #mask logits through one hot
            huber = losses.Huber(self.delta)
            loss = huber(actual_values, selected_action_values)
        #trainable variables are automatically watched
        variables = self.dqn.trainable_variables
        #compute gradients w.r.t. loss
        gradients = tape.gradient(loss, variables)
        self.optimiser.apply_gradients(grads_and_vars=zip(gradients, variables))
        return loss

    def _gradient_step(self):
        """
        train's gradient step for targets train has computed (in numpy, as always), as one compiled graph built once: the chosen actions'
        Q values, the Huber loss, gradients and one optimiser step. It gives bit for bit the weights, optimiser state and loss of the
        eager step (benchmarks/check_tf_identity.py), without eager TensorFlow's per-operation overhead (about 11 -> 1.3 ms). Not for
        networks with an action mask (their eager step is kept as it was)
        """
        if self._compiled_gradient_step is None:
            variables = self.dqn.trainable_variables
            #the optimiser's own variables must exist before the graph is traced (the eager step builds them on its first step)
            self.optimiser.build(variables)
            huber = losses.Huber(self.delta)
            def step(states, actions, actual_values):
                with tf.GradientTape() as tape:
                    one_hot = tf.one_hot(actions, self.n_actions)
                    selected_action_values = tf.math.reduce_sum(self.dqn(states) * one_hot, axis=1)
                    loss = huber(actual_values, selected_action_values)
                gradients = tape.gradient(loss, variables)
                self.optimiser.apply_gradients(grads_and_vars=zip(gradients, variables))
                return loss
            self._compiled_gradient_step = tf.function(step, input_signature=[tf.TensorSpec([None, *self.n_features], tf.float32),
                                                                              tf.TensorSpec([None], tf.int64), tf.TensorSpec([None], tf.float64)])
        return self._compiled_gradient_step

    def _compiled_step(self, TargetNet):
        """
        train's learning step from a sampled batch, as one compiled graph: targets from TargetNet (the best allowed next action), Huber
        loss on the chosen actions' Q values, one optimiser step. Built once per target network
        """
        if id(TargetNet) not in self._compiled_steps:
            variables = self.dqn.trainable_variables
            #the optimiser's own variables must exist before the graph is traced
            self.optimiser.build(variables)
            huber = losses.Huber(self.delta)
            mask = None if self.action_mask is None else tf.constant(self.action_mask)
            def step(states, actions, rewards, states_next, dones):
                next_values = TargetNet.dqn(states_next)
                if mask is not None:
                    next_values = tf.where(mask, next_values, tf.fill(tf.shape(next_values), -np.inf))
                actual_values = tf.where(dones, rewards, rewards + self.gamma * tf.reduce_max(next_values, axis=1))
                with tf.GradientTape() as tape:
                    selected_action_values = tf.math.reduce_sum(self.dqn(states) * tf.one_hot(actions, self.n_actions), axis=1)
                    loss = huber(actual_values, selected_action_values)
                self.optimiser.apply_gradients(zip(tape.gradient(loss, variables), variables))
                return loss
            self._compiled_steps[id(TargetNet)] = tf.function(step, reduce_retracing=True)
        return self._compiled_steps[id(TargetNet)]

    def choose_action(self, observation, epsilon):
        """
        Choose an action randomly or using network with e-greedy probability (only among allowed actions, if there is an action mask)
        """
        if self.action_mask is not None:
            return self._choose_allowed_action(observation, epsilon)
        if self.exploration_rng.uniform(0,1) < epsilon:
            if self.action_groups is not None:
                return self._random_by_type()
            a = self.actions[self.exploration_rng.integers(len(self.actions))]
            action = self.actions.index(a)
        else:
            action_values = self.predict(np.atleast_2d(observation))
            action = np.argmax(action_values)
        return action

    def _choose_allowed_action(self, observation, epsilon):
        if self.exploration_rng.uniform(0,1) < epsilon:
            if self.action_groups is not None:
                return self._random_by_type()
            return int(self.exploration_rng.choice(np.flatnonzero(self.action_mask)))
        return int(np.argmax(self._masked(self.predict(np.atleast_2d(observation)))))

    def _random_by_type(self):
        """A random action by type: a type among those with an allowed action, then an allowed action of it, each uniformly"""
        allowed = np.ones(self.n_actions, dtype=bool) if self.action_mask is None else self.action_mask
        groups = [g for g in ([i for i in group if allowed[i]] for group in self.action_groups) if g]
        group = groups[self.exploration_rng.integers(len(groups))]
        return int(group[self.exploration_rng.integers(len(group))])

    def _masked(self, action_values):
        """
        Q values with every masked action's set to -inf, so it is never the best
        """
        values = np.array(action_values, dtype=float)
        values[..., ~self.action_mask] = -np.inf
        return values
    
    def predict(self, inputs):
        """
        Predict runs forward pass of network and returns logits (non-normalised predictions) for actions
        Keras model by default recognises input as batch so want to have at least 2 dimensions even if a single state
        Runs as one compiled graph, built once per network: the same Q values, bit for bit, as calling the network eagerly, without
        eager Keras's overhead on every call (no gradient is taken through it: train calls the network itself inside its tape).
        A network with an action mask (Fruit Market, whose training step is already compiled) is called eagerly, as before: in 1 of
        about 16 benchmark runs with this graph, Fruit Market's compiled training step failed with a shape error, never seen without it
        """
        if self.action_mask is not None:
            return self.dqn(np.atleast_2d(inputs.astype('float32')))
        if self._compiled_predict is None:
            network = self.dqn
            self._compiled_predict = tf.function(lambda states: network(states),
                                                 input_signature=[tf.TensorSpec([None, *self.n_features], tf.float32)])
        actions = self._compiled_predict(np.atleast_2d(inputs.astype('float32')))
        return actions
    
    def add_experience(self, experience):
        """
        Add experience to experience replay buffer
        """
        #check we haven't exceeded size of replay buffer
        if len(self.experience["s"]) >= self.max_experiences:
            for key in self.experience.keys():
                self.experience[key].pop(0)
        #add experience to replay buffer
        for key, value in experience.items():
            self.experience[key].append(value)
    
    def optimiser_state(self):
        """
        The optimiser's variables (its step count and moment estimates), so a continued run can carry on learning where it stopped
        """
        self.optimiser.build(self.dqn.trainable_variables)
        return [v.numpy() for v in self.optimiser.variables]

    def restore_optimiser_state(self, values):
        self.optimiser.build(self.dqn.trainable_variables)
        if len(values) != len(self.optimiser.variables):
            raise ValueError(f"the saved optimiser state has {len(values)} variables, this optimiser {len(self.optimiser.variables)}")
        for variable, value in zip(self.optimiser.variables, values):
            variable.assign(value)

    def copy_weights(self, QNet):
        """
        Copy weights of q net to target net every n steps
        """
        variables1 = self.dqn.trainable_variables
        variables2 = QNet.dqn.trainable_variables
        for v1, v2 in zip(variables1, variables2):
            v1.assign(v2.numpy())