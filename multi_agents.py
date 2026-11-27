"""
multi_agents.py
---------------
THE MAZE RUNNER - Mini Project 2: Adversarial Search

This is where you write Thomas's agents (Questions 1-5).

An agent has a method getAction(gameState) that returns one of
gameState.getLegalActions(0): 'North', 'South', 'East', 'West' or 'Stop'.
Read the GameState methods in game.py before you start.

  * Thomas is agent 0. The Grievers are agents 1, 2, ..., n-1, where
    n = gameState.getNumAgents(). They move in that order.
  * ONE PLY is one move by every agent: Thomas, then each Griever. A search
    of depth 2 looks two plies ahead (Thomas, every Griever, Thomas, every
    Griever) and then calls self.evaluationFunction on the states it reaches.
  * Stop expanding at the depth limit OR when the game is over
    (state.isWin() or state.isLose()), and evaluate that state with
    self.evaluationFunction.
  * Generate successors with state.generateSuccessor(agentIndex, action),
    taking the actions in the order getLegalActions returns them. 
  * If several actions at the root tie for the best value, return the FIRST
    of them.
"""

import random

import util
from game import Agent
from maze import STOP


# ----------------------------------------------------------------------
# Q0 (worked example, not graded): the beeline
# ----------------------------------------------------------------------
class BeelineAgent(Agent):
    """
    Not a real game-playing agent: Thomas runs straight for the nearest code
    piece (or for the exit once it is open) and ignores the Grievers
    completely. It shows you how to read a GameState and how to look one move
    ahead. Try it:
        python play.py -a beeline -l duel            (often escapes)
        python play.py -a beeline -l arena_medium    (runs into a Griever)
    """

    def getAction(self, gameState):
        pos = gameState.getRunnerPosition()
        targets = list(gameState.getKeys()) or [gameState.getExit()]
        best, bestDistance = STOP, float('inf')
        for action in gameState.getLegalActions(self.index):
            nextState = gameState.generateRunnerSuccessor(action)
            nextPos = nextState.getRunnerPosition()
            d = min(gameState.mazeDistance(nextPos, t) for t in targets)
            if d < bestDistance:
                best, bestDistance = action, d
        return best


# ----------------------------------------------------------------------
# Q1: Reflex agent
# ----------------------------------------------------------------------
class ReflexAgent(Agent):
    """
    A reflex agent looks at the moves available right now and picks the one
    that leads to the best-looking state, according to evaluationFunction.
    It does not look further ahead.

    getAction is written for you. Your job is evaluationFunction.
    """

    def getAction(self, gameState):
        legalMoves = gameState.getLegalActions()

        # Score every move and pick one of the best (ties broken at random).
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices)
        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Q1: return a number that is HIGHER for better moves.

        The code below pulls some useful information out of the state that
        'action' leads to. Things worth thinking about: how far away is the
        next code piece (or the exit, once it is open)? How close are the
        Grievers? Is standing still ever a good idea?

        gameState.mazeDistance(pos1, pos2) gives the real distance through
        the maze, and util.manhattanDistance(pos1, pos2) the straight-line
        grid distance.
        """
        next_state = currentGameState.generateRunnerSuccessor(action)
        pos = next_state.getRunnerPosition()
        keys = next_state.getKeys()
        grievers = next_state.getGrieverPositions()

        # target score-> if closer to target then get higher score
        #if we have keys to collect then our targets are the keys
        #else the only target is the exit
        if len(keys) > 0:
            targets = keys
        else:
            targets = [next_state.getExit()]

        # here we find the shortest maze distance to  target
        shortest_distance = None
        for t in targets:
            d = next_state.mazeDistance(pos, t)
            if shortest_distance is None:
                shortest_distance = d
            elif d < shortest_distance:
                shortest_distance = d

        #distance into a score -> closer then bigger score
        target_score = 1.0 / (shortest_distance + 1)

        #calculate the greiever danger 
        #panalise being close to griever
        #only count grievers within 3 maze-steps
        #subtract 100/(d+0.1) so closer=much worse
        griever_score = 0
        for gpos in grievers:
            d = next_state.mazeDistance(pos, gpos)
            if d <= 3:
                griever_score = griever_score - (100.0 / (d + 0.1))

        # finad total
        total = next_state.getScore() + target_score + griever_score
        return total


def scoreEvaluationFunction(currentGameState):
    """
    The default evaluation function for the search agents: just the score.
    """
    return currentGameState.getScore()


class MultiAgentSearchAgent(Agent):
    """
    Common parent of MinimaxAgent, AlphaBetaAgent and ExpectimaxAgent.
    You do not need to change anything here, but you will use
    self.depth and self.evaluationFunction.

    Do NOT change this class.
    """

    def __init__(self, evalFn='scoreEvaluationFunction', depth='2'):
        Agent.__init__(self, 0)     # Thomas is always agent 0
        self.evaluationFunction = globals()[evalFn] if isinstance(evalFn, str) else evalFn
        self.depth = int(depth)


# ----------------------------------------------------------------------
# Q2: Minimax
# ----------------------------------------------------------------------
class MinimaxAgent(MultiAgentSearchAgent):
    """
    Q2: Thomas maximises, every Griever minimises.
    """

    def getAction(self, gameState):
        """
        Returns the minimax action from gameState, searching self.depth plies
        and evaluating the states at the bottom with self.evaluationFunction.

        Useful methods:
            gameState.getLegalActions(agentIndex)
            gameState.generateSuccessor(agentIndex, action)
            gameState.getNumAgents()
            gameState.isWin(), gameState.isLose()

        Hint: a recursive helper value(state, agentIndex, depth) is the most
        natural way to write this. Work out which agent moves next, and when
        the depth goes up.
        """
        "*** YOUR CODE HERE ***"
        
        num_agents = gameState.getNumAgents()
        best_action = None
        best_value = float('-inf')

        
        # Thomas (agent 0) maximises
        # Grievers (agents 1..N-1) minimise
        def value(state, agent_index, depth):
            # base case-> game ended or Thomas has acted self.depth times
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            if agent_index == 0 and depth == self.depth:
                return self.evaluationFunction(state)

            # whose turn is next? 
            #increase depth by 1 only when the turn comes back around to
            #thomas (agent 0) means one full round has passed
            next_agent = (agent_index + 1) % num_agents
            if next_agent == 0:
                next_depth = depth + 1
            else:
                next_depth = depth

            #recursively score every legal move for the current agent
            vals = []
            for action in state.getLegalActions(agent_index):
                successor = state.generateSuccessor(agent_index, action)
                vals.append(value(successor, next_agent, next_depth))

            #thomas max 
            #everyone else mini
            if agent_index == 0:
                return max(vals)
            else:
                return min(vals)
        
        root_next_agent = 1 % num_agents
        if root_next_agent == 0:
            root_next_depth = 1
        else:
            root_next_depth = 0

        #try every legal thomas move and keep the one with the highest value
        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)
            v = value(successor, root_next_agent, root_next_depth)
            if v > best_value:
                best_value = v
                best_action = action

        return best_action



# ----------------------------------------------------------------------
# Q3: Alpha-beta pruning
# ----------------------------------------------------------------------
class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Q3: minimax with alpha-beta pruning.
    """

    def getAction(self, gameState):
        """
        Returns the same action as MinimaxAgent, but skips the parts of the
        tree that cannot change the decision.

        Do NOT prune on equality: prune only when a value is STRICTLY better
        than the bound (v > beta at Thomas's levels, v < alpha at a
        Griever's levels). Remember to update alpha at the root as well.
        """
        "*** YOUR CODE HERE ***"
        num_agents = gameState.getNumAgents()
        # thomas (agent 0) max and tracking alpha = best score he can force
        # grievers min and tracking beta = best score they can force.
        # prune a MAX branch when v > beta, a MIN branch when v < alpha.
        def value(state, agent_index, depth, alpha, beta):
            #base case
            if state.isWin():
                return self.evaluationFunction(state)
            if state.isLose():
                return self.evaluationFunction(state)
            if agent_index == 0 and depth == self.depth:
                return self.evaluationFunction(state)
            
            #whose turn is next?
            #move to the next agent in the turn order
            #if we passed the last griever loop back to thomas (agent 0)
            next_agent = agent_index + 1
            if next_agent == num_agents:
                next_agent = 0

           # add 1 to depth only when the turn goes back to thomas
            if next_agent == 0:
                next_depth = depth + 1
            else:
                next_depth = depth

            # if agent is 0 means thomas then it want biggest score
            if agent_index == 0:
                v = float('-inf')
                
                #try every move Thomas can make
                for action in state.getLegalActions(0):
                    successor = state.generateSuccessor(0, action)
                    child_value = value(successor, next_agent, next_depth,alpha, beta)  #child_value = the score of what happens after that move

                    #there we keep the biggest value seen so far
                    if child_value > v:
                        v = child_value

                    # prune-> griever above would block this branch anyway so stop
                    if v > beta:
                        return v

                   # update alpha to our best score so far
                    if v > alpha:
                        alpha = v

                return v

            # if agent is other than 0  means griever then it want smallest score
            else:
                v = float('inf')

                for action in state.getLegalActions(agent_index):
                    successor = state.generateSuccessor(agent_index, action)
                    child_value = value(successor, next_agent, next_depth,alpha, beta)

                    # there we keep the smallest value seen so far
                    if child_value < v:
                        v = child_value

                    # prune-> thomas above would never allow this so stop
                    if v < alpha:
                        return v

                    # update beta to the lowest score so far
                    if v < beta:
                        beta = v

                return v

        root_next_agent = 1 % num_agents
        if root_next_agent == 0:
            root_next_depth = 1
        else:
            root_next_depth = 0
        #this is the top or root means MAX so thomas wants the biggest score
        best_action = None
        best_value = float('-inf')
        alpha = float('-inf')
        #try every move
        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)
            v = value(successor, root_next_agent, root_next_depth, alpha, float('inf'))

            # if this move is better than the best so far keep it
            if v > best_value:
                best_value = v
                best_action = action

            #update alpha to our best score so far
            #next moves can then skip branches that cannot beat it
            if best_value > alpha:
                alpha = best_value

        return best_action

# ----------------------------------------------------------------------
# Q4: Expectimax
# ----------------------------------------------------------------------
class ExpectimaxAgent(MultiAgentSearchAgent):
    """
    Q4: Thomas maximises; every Griever is a chance node.
    """
    def getAction(self, gameState):
        """
        Returns the expectimax action from gameState, searching self.depth
        plies. Model every Griever as choosing uniformly at random among its
        legal actions, so a Griever's value is the AVERAGE of its children.
        """
        "*** YOUR CODE HERE ***"
        numsAgents=gameState.getNumAgents()
        def value(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
            nextAgentIndex = (agentIndex + 1) % numsAgents
            nextDepth = depth+1 if nextAgentIndex == 0 else depth
            values=[value(state.generateSuccessor(agentIndex, action),nextAgentIndex, nextDepth) 
                    for action in state.getLegalActions(agentIndex)]
            
            if agentIndex==0:  # Thomas's turn (maximizing player)
                return max(values)
            return sum(values)/len(values) # Griever's turn (chance node)
        nextAgentIndex = 1%numsAgents
        nextDepth =1 if nextAgentIndex==0 else 0
        bestAction,bestValue=None,float('-inf')
        for action in gameState.getLegalActions(0):
            v=value(gameState.generateSuccessor(0,action),nextAgentIndex,nextDepth)
            if v>bestValue:
                bestValue=v
                bestAction=action
        return bestAction

    
# ----------------------------------------------------------------------
# Q5: Evaluation function
# ----------------------------------------------------------------------
def betterEvaluationFunction(currentGameState):
    """
    Q5: a much better evaluation function for the search agents.

    Unlike the Q1 evaluation function, this one scores a STATE, not an
    action. Describe what it does here and in your report:

    DESCRIPTION: <write something here>
    """
    "*** YOUR CODE HERE ***"
    if currentGameState.isWin() or currentGameState.isLose():
        return currentGameState.getScore()
    pos=currentGameState.getRunnerPosition()
    remainingKeys=set(currentGameState.getKeys())
    exitPos=currentGameState.getExit()
    tour=0
    here = pos
    while remainingKeys:
        nearestKey=min(remainingKeys,key=lambda k: currentGameState.mazeDistance(here,k))
        tour+=currentGameState.mazeDistance(here,nearestKey)
        here=nearestKey
        remainingKeys.discard(nearestKey)
    tour+=currentGameState.mazeDistance(here,exitPos)
    value=currentGameState.getScore()- TOUR_WEIGHT*tour
    for g in currentGameState.getGrieverPositions():
        dist=currentGameState.mazeDistance(pos,g)
        if dist<=DANGER_RANGE:
            value-=DANGER_WEIGHT*(DANGER_RANGE-dist+1)
    return value    
        
TOUR_WEIGHT=1.5
DANGER_RANGE=2
DANGER_WEIGHT=5.0


# Abbreviation
better = betterEvaluationFunction
