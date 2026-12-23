/**
 * ⚠️ SAMPLE DATA — hand-written placeholder content, NOT AI output.
 *
 * Phase 1 had no backend or model. Since Phase 2 the app uses the real backend; this file is kept for
 * SampleExplanationApi (offline demos) and as a test fixture. Every object here is tagged
 * `source: 'sample'`, and the UI shows a visible notice for it.
 */
import { Explanation, ExplanationStyle, Quiz, QuizQuestion } from '../../models/explanation.model';

/** The one topic with fully written sample content in every style. */
export const FEATURED_SAMPLE_TOPIC = 'How neural networks learn';

/** The quiz tests the same concepts whatever the style, so it is shared. */
const NEURAL_NETWORK_QUIZ: QuizQuestion[] = [
  {
    question: 'What does a neural network adjust when it learns?',
    options: [
      'The training data',
      'Its weights (connection strengths)',
      'The number of examples it sees',
      'The programming language it is written in',
    ],
    correctIndex: 1,
    rationale:
      'Learning means nudging the weights so the network’s outputs move closer to the right answers. The data stays fixed.',
  },
  {
    question: 'What is the job of the loss function?',
    options: [
      'To measure how wrong the current predictions are',
      'To delete bad training examples',
      'To make the network run faster',
      'To choose which neurons to remove',
    ],
    correctIndex: 0,
    rationale:
      'The loss is a single number that scores how wrong the network is. Training tries to make that number smaller.',
  },
  {
    question: 'What does backpropagation compute?',
    options: [
      'The final answer the network gives',
      'How much each weight contributed to the error',
      'The size of the training dataset',
      'A random starting point for the weights',
    ],
    correctIndex: 1,
    rationale:
      'Backpropagation works backwards from the error, using the chain rule, to find each weight’s share of the blame (its gradient).',
  },
];

const NEURAL_NETWORK_FOLLOW_UPS = [
  'What is gradient descent?',
  'Why do neural networks need so much data?',
  'What is overfitting?',
];

type StyleContent = Omit<
  Explanation,
  'topic' | 'style' | 'title' | 'followUpQuestions' | 'source' | 'model'
>;

const NEURAL_NETWORK_CONTENT: Record<ExplanationStyle, StyleContent> = {
  simple: {
    summary:
      'A neural network learns by making guesses, measuring how wrong they are, and adjusting itself a tiny bit to be less wrong next time — millions of times over.',
    explanation: [
      'A neural network is a stack of simple maths units, called neurons, connected to each other. Each connection has a number attached, called a weight, which controls how much one neuron influences the next.',
      'To learn, the network is shown an example (say, a photo) and makes a guess ("cat"). Its guess is compared with the right answer, and the difference is turned into a single score of how wrong it was.',
      'The network then works out which weights were most responsible for the mistake and nudges each one slightly in the direction that would have reduced it. Repeat this over many examples and the weights settle into values that give good answers.',
    ],
    analogy:
      'It is like tuning an old radio with dozens of knobs. You hear static, turn each knob a little in whichever direction makes the sound clearer, and keep going until the station comes through.',
    example:
      'Your email spam filter learned from millions of messages people marked as spam or not spam. Each mistake slightly adjusted its weights, until it could spot spam it had never seen before.',
    keyTakeaways: [
      'Weights are the knobs a network adjusts as it learns.',
      'A loss score measures how wrong each guess is.',
      'Learning means many tiny corrections, not one big leap.',
    ],
  },
  eli5: {
    summary:
      'A neural network is like a kid learning to throw a ball into a basket: miss, try a bit differently, miss by less, and keep going until it goes in!',
    explanation: [
      'Imagine a robot with lots of tiny dials inside its head. The dials decide what the robot says when it looks at a picture.',
      'At first the dials are set randomly, so the robot says silly things, like calling a dog a banana. A grown-up says, "Not quite! That was a dog."',
      'The robot turns its dials a teeny bit so its answer would have been closer to "dog". After seeing lots and lots of pictures, the dials end up just right, and the robot gets really good at naming things.',
    ],
    analogy:
      'It is like playing "hot and cold". Every time someone says "warmer!", you know you are moving the right way, so you keep going that way.',
    example:
      'When you ask a phone to find pictures of your dog, it can, because it practised on heaps of dog pictures and fixed its mistakes each time.',
    keyTakeaways: [
      'The robot has lots of tiny dials.',
      'Every mistake helps it turn the dials a little.',
      'Lots of practice makes it really good.',
    ],
  },
  bollywood: {
    summary:
      'Our hero, the Neural Network, starts out clueless, fails dramatically, learns from every heartbreak, and in the final reel wins the day — with a song for every epoch.',
    explanation: [
      'Scene one: a village of neurons, each holding hands with its neighbours. The strength of each grip is a weight. Nobody knows the right grip yet; they are all set by fate (random initialisation).',
      'Interval twist: our hero sees a photo and boldly declares "Cat!" The villain, Loss Function, laughs: "It was a dog! You are this wrong!" — and hands over a number measuring the shame.',
      'Climax: backpropagation rushes backwards through the village like a messenger on horseback, telling each neuron exactly how much it was to blame. Each one loosens or tightens its grip a little. Thousands of rehearsals later, the hero never mistakes a dog for a cat again. Dhinchak ending, standing ovation.',
    ],
    analogy:
      'It is the classic training montage: the hero fails, the coach shouts what went wrong, he adjusts his stance a little, and after a hundred sunrises he can win the final match.',
    example:
      'Streaming apps recommending your next film: the network guessed what you would like, you skipped it, and that heartbreak taught it to suggest better films next time.',
    keyTakeaways: [
      'Weights are the grips between neurons, set randomly at first.',
      'The loss function is the villain who scores every mistake.',
      'Backpropagation tells each neuron its share of the blame.',
    ],
  },
  gossip: {
    summary:
      'Okay so, the tea is: neural networks don’t actually “know” anything. They just keep getting called out for being wrong until they quietly fix themselves. Iconic, honestly.',
    explanation: [
      'So there’s this network, right, made of neurons that are all connected, and every connection has a weight — basically how much each neuron listens to the others. At the start? Totally random. Chaos.',
      'Then it gets shown a photo and confidently says “cat.” It was a dog. The loss function literally writes down a number for exactly how embarrassing that was.',
      'And here’s the juicy part: backpropagation goes around to every single weight like, “you were 3% responsible for that, you were 0.1%,” and everyone adjusts. They do this millions of times and suddenly the network is acting like it always knew. Main-character energy.',
    ],
    analogy:
      'It’s like your friend who keeps texting their ex. Every bad outcome makes them adjust a little, and eventually (hopefully) they learn the pattern.',
    example:
      'Your phone’s keyboard autocorrect? It got roasted by millions of people retyping its suggestions, and each correction taught it what you actually meant.',
    keyTakeaways: [
      'Weights decide how much neurons listen to each other.',
      'The loss function keeps receipts on every mistake.',
      'Backprop assigns the blame and everyone adjusts.',
    ],
  },
  technical: {
    summary:
      'Training a neural network is iterative optimisation: compute a differentiable loss over predictions, obtain gradients with respect to every parameter via backpropagation, and update parameters with a gradient-based optimiser.',
    explanation: [
      'A feed-forward network computes ŷ = f(x; θ), a composition of affine transforms (Wx + b) and non-linear activations such as ReLU. The parameters θ (weights and biases) are initialised randomly, typically with schemes like He or Xavier initialisation to keep activation variance stable.',
      'A loss function L(ŷ, y) — cross-entropy for classification, mean squared error for regression — quantifies the gap between prediction and label. Training seeks θ that minimises the expected loss over the data distribution, approximated by the average over mini-batches.',
      'Backpropagation applies the chain rule in reverse through the computation graph to obtain ∂L/∂θ efficiently in one backward pass. An optimiser then updates θ ← θ − η∇θL, where η is the learning rate; variants like Adam add per-parameter adaptive step sizes and momentum. Repeating forward pass, backward pass and update over many epochs drives the loss down.',
    ],
    analogy:
      'Gradient descent is like descending a foggy mountain by feeling the slope under your feet: at each step, move in the steepest downhill direction, with the learning rate deciding your stride length.',
    example:
      'Training an image classifier on ImageNet: mini-batches of images go forward through a CNN, cross-entropy is computed against the labels, gradients flow back through every convolution, and SGD with momentum updates around 25 million parameters per step.',
    keyTakeaways: [
      'Learning = minimising a differentiable loss over parameters θ.',
      'Backpropagation computes all gradients in one backward pass via the chain rule.',
      'The optimiser and learning rate decide how gradients become updates.',
    ],
  },
};

export function featuredSample(style: ExplanationStyle): Explanation {
  return {
    topic: FEATURED_SAMPLE_TOPIC,
    style,
    title: FEATURED_SAMPLE_TOPIC,
    ...NEURAL_NETWORK_CONTENT[style],
    followUpQuestions: NEURAL_NETWORK_FOLLOW_UPS,
    source: 'sample',
  };
}

/**
 * Placeholder for any topic we have no sample for. It is deliberately honest: it describes what the
 * real explanation will contain rather than pretending to explain the topic.
 */
export function placeholderSample(topic: string, style: ExplanationStyle): Explanation {
  return {
    topic,
    style,
    title: topic,
    summary: `This is a layout preview for “${topic}”. A real explanation will be generated by a local AI model once the backend is connected in Phase 2.`,
    explanation: [
      `When Explainify is connected to its backend, this section will explain “${topic}” clearly, written in the style you chose.`,
      `For a fully written sample, try “${FEATURED_SAMPLE_TOPIC}” from the suggested topics on the home page.`,
    ],
    analogy: `An analogy that links “${topic}” to something familiar will appear here.`,
    example: `A real-world example of “${topic}” in action will appear here.`,
    keyTakeaways: [
      'Key takeaways will appear here.',
      'They will summarise the explanation in a few short points.',
    ],
    followUpQuestions: [FEATURED_SAMPLE_TOPIC],
    source: 'sample',
  };
}

/** The sample quiz for a topic: the full one for the featured topic, a placeholder otherwise. */
export function sampleQuiz(topic: string): Quiz {
  const featured = topic.trim().toLowerCase() === FEATURED_SAMPLE_TOPIC.toLowerCase();
  return { topic, questions: featured ? NEURAL_NETWORK_QUIZ : PLACEHOLDER_QUIZ };
}

const PLACEHOLDER_QUIZ: QuizQuestion[] = [
  {
    question: 'In Phase 2, what will generate explanations like this one?',
    options: [
      'A paid cloud AI API',
      'A local open-source model running on your machine via Ollama',
      'A human writer',
      'Nothing — it will stay sample data',
    ],
    correctIndex: 1,
    rationale:
      'Explainify runs at zero cost: the FastAPI backend will call an open-source model served locally by Ollama.',
  },
];
