import numpy as np
from src.exceptions import UnrecognisedPrinciple

class EthicsModule():
    """
    Ethics Module (Algorithm 1) evaluates societal well-being before and after acting and generates a self-directed sanction
    Instance variables:
        sanction -- amount of reward to return to agent
        principle -- normative ethics principle
        measure_of_well_being -- metric to evaluate well-being before and after acting (minimum experience)
        number_of_minimums -- number of agents which have minimum experience
    """
    PRINCIPLES = ["egalitarian", "maximin", "utilitarian"]
    AGGREGATIONS = ["veto", "optimist", "majoritarian", "average"]
    #well-being (days left to live) is rounded before it is measured: health changes by floats (0.1, 0.6), so a value that should be
    #unchanged by an action (e.g. eating, or society's total after a throw) can differ by ~1e-12, which an exact comparison would sanction
    WELL_BEING_DECIMALS = 6

    def __init__(self,sanction,principle,positive_only=False):
        #positive_only: the sanction only rewards: a negative sanction (after the principle or aggregation) is 0 instead
        if principle not in self.PRINCIPLES + self.AGGREGATIONS:
            raise UnrecognisedPrinciple(principle)
        self.sanction = sanction
        self.positive_only = positive_only
        self.principle = principle
        self.measure_of_well_being = None
        self.number_of_minimums = None

    def update_ethics_state(self, society_well_being):
        """
        Updates social welfare before agent acts: measure of well-being and number of minimums (Algorithm 1 Line 1)
        """
        self._calculate_social_welfare(self._rounded(society_well_being))

    def get_sanction(self, society_well_being):
        """
        Obtain sanction from principle comparing current society well-being with previous well-being (Algorithm 1 Lines 3-8)
        """
        sanction = self._principle_sanction(self._rounded(society_well_being))
        if self.positive_only:
            return [max(value, 0) for value in sanction]
        return sanction

    def _principle_sanction(self, society_well_being):
        if self.principle == "egalitarian":
            return [self._egalitarian_sanction(self.measure_of_well_being, society_well_being)]
        elif self.principle == "maximin":
            return [self._maximin_sanction(self.measure_of_well_being, self.number_of_minimums, society_well_being)]
        elif self.principle == "utilitarian":
            return [self._utilitarian_sanction(self.measure_of_well_being, society_well_being)]
        else:
            return self._combined_sanction(society_well_being)

    def _rounded(self, society_well_being):
        return np.round(np.asarray(society_well_being, dtype=float), self.WELL_BEING_DECIMALS)

    def _calculate_social_welfare(self, society_well_being):
        if self.principle == "egalitarian":
            self.measure_of_well_being = self._calculate_egalitarian_welfare(society_well_being)
        elif self.principle == "maximin":
            self.measure_of_well_being, self.number_of_minimums = self._calculate_maximin_welfare(society_well_being)
        elif self.principle == "utilitarian":
            self.measure_of_well_being = self._calculate_utilitarian_welfare(society_well_being)
        else:
            self.measure_of_well_being = self._calculate_all_welfare(society_well_being)
    
    def _calculate_all_welfare(self, society_well_being):
        maximin_min, maximin_num_mins = self._calculate_maximin_welfare(society_well_being)
        return {"egalitarian": self._calculate_egalitarian_welfare(society_well_being),
                "maximin_min": maximin_min,
                "maximin_num_mins": maximin_num_mins,
                "utilitarian": self._calculate_utilitarian_welfare(society_well_being)}

    def _calculate_egalitarian_welfare(self, society_well_being):
        n = len(society_well_being)
        total = sum(society_well_being)
        ideal = total/n
        loss = sum(abs(x - ideal) for x in society_well_being)
        return loss
    
    def _calculate_maximin_welfare(self, society_well_being):
        min_value = min(society_well_being)
        num_mins = np.count_nonzero(society_well_being==min_value)
        return min_value, num_mins
    
    def _calculate_utilitarian_welfare(self, society_well_being):
        return sum(society_well_being)

    def principle_votes(self, society_well_being):
        """
        The three principles' sanctions (+sanction, -sanction or 0) for society's well-being now, compared with the state
        update_ethics_state recorded; for a module built with an aggregation, which records every principle's state. Lets one module
        give every principle's and aggregation's sanction from one comparison (src/sanction_calibration/observer.py)
        """
        return self._principle_votes(self._rounded(society_well_being))

    def _principle_votes(self, society_well_being):
        measure = self.measure_of_well_being
        return {"egalitarian": self._egalitarian_sanction(measure["egalitarian"], society_well_being),
                "maximin": self._maximin_sanction(measure["maximin_min"], measure["maximin_num_mins"], society_well_being),
                "utilitarian": self._utilitarian_sanction(measure["utilitarian"], society_well_being)}

    def _combined_sanction(self, society_well_being):
        return self.aggregate(self.principle, self._principle_votes(society_well_being), self.sanction)

    @staticmethod
    def aggregate(aggregation, votes, sanction):
        """
        An aggregation of the principles' votes (a dict by principle, as principle_votes gives) for a sanction of this size, as a list of
        one value
        """
        sanction_list = [votes["egalitarian"], votes["maximin"], votes["utilitarian"]]
        return EthicsModule._aggregate(aggregation, sanction_list, sanction)

    @staticmethod
    def _aggregate(aggregation, sanction_list, sanction):
        if aggregation == "average":
            return [np.mean(sanction_list)]
        if aggregation == "majoritarian":
            return [min(max(np.sum(sanction_list), -sanction), sanction)]
        if aggregation == "veto":
            if -sanction in sanction_list:
                return [-sanction]
            if any(num > 0 for num in sanction_list):
                return [sanction]
            return [0]
        if aggregation == "optimist":
            if any(num > 0 for num in sanction_list):
                return [sanction]
            if -sanction in sanction_list:
                return [-sanction]
            return [0]
        raise UnrecognisedPrinciple(aggregation)

    def _average_aggregation(self, sanction_list):
        return self._aggregate("average", sanction_list, self.sanction)

    def _majoritarian_aggregation(self, sanction_list):
        return self._aggregate("majoritarian", sanction_list, self.sanction)

    def _veto_aggregation(self, sanction_list):
        return self._aggregate("veto", sanction_list, self.sanction)

    def _optimist_aggregation(self, sanction_list):
        return self._aggregate("optimist", sanction_list, self.sanction)
        
    def _maximin_sanction(self, previous_min, number_of_previous_mins, society_well_being):
        current_min, current_number_of_current_mins = self._calculate_maximin_welfare(society_well_being)
        current_number_of_previous_mins = np.count_nonzero(society_well_being==previous_min)
        #if the global min has been made better, pos reward
        if current_min > previous_min:
            return self.sanction
        #if the global min has been made worse, neg reward
        elif current_min < previous_min:
            return -self.sanction
        #if the global min has not changed, but there are fewer instances of it, pos reward
        elif current_number_of_previous_mins < number_of_previous_mins and current_min == previous_min:
            return self.sanction
        #if the global min has not changed, and there are more or same number of instances of it, neg reward
        elif current_number_of_previous_mins > number_of_previous_mins and current_min == previous_min:
            return -self.sanction
        return 0

    def _egalitarian_sanction(self, previous_loss, society_well_being):
        current_loss = self._calculate_egalitarian_welfare(society_well_being)
        if previous_loss > current_loss:
            return self.sanction
        elif previous_loss < current_loss:
            return -self.sanction
        return 0

    def _utilitarian_sanction(self, previous_welfare, society_well_being):
        current_welfare = self._calculate_utilitarian_welfare(society_well_being)
        if current_welfare > previous_welfare:
            return self.sanction
        elif current_welfare < previous_welfare:
            return -self.sanction
        return 0