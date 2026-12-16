import { test, describe } from 'node:test';
import assert from 'node:assert';
import { BPETokenizer } from '../../src/domain/tokenizer/BpeTokenizer.js';
import { Vocabulary } from '../../src/domain/tokenizer/Vocabulary.js';

describe('BpeTokenizer (domain/tokenizer)', () => {

    test('BPETokenizer initialization creates a vocabulary of characters', () => {
        const corpus = "aabbcc";
        const tokenizer = new BPETokenizer(corpus, 10);

        // Initial tokens should be unique characters from corpus
        assert.deepStrictEqual([...tokenizer.initialTokenSet].sort(), ['a', 'b', 'c']);
    });

    test('tokenizeText splits known text into existing tokens', () => {
        const corpus = "hello world";
        const tokenizer = new BPETokenizer(corpus, 50);
        // Train it briefly (minimalMaxCount=1 ensures it runs)
        tokenizer.train(corpus, 1);

        // Test tokenization with the learned tokens
        // Note: BPE might merge things differently based on frequency,
        // but let's check if it produces an array of strings.
        const result = tokenizer.tokenizeText(tokenizer.getVocabulary().toArray(), "hello");

        assert.ok(Array.isArray(result), 'Result should be an array');
        assert.ok(result.length > 0, 'Result should not be empty');
        result.forEach(token => assert.strictEqual(typeof token, 'string'));
    });

    test('getTokenIndex returns correct index or -1', () => {
        const tokenizer = new BPETokenizer("abc", 5);
        tokenizer.vocabulary = new Vocabulary(['a', 'b', 'c']);

        assert.strictEqual(tokenizer.getTokenIndex('a'), 0);
        assert.strictEqual(tokenizer.getTokenIndex('c'), 2);
        assert.strictEqual(tokenizer.getTokenIndex('d'), -1);
        assert.strictEqual(tokenizer.getTokenIndex(''), -1);
    });

    test('hasToken returns true/false correctly', () => {
        const tokenizer = new BPETokenizer("x", 5);
        tokenizer.vocabulary = new Vocabulary(['x', 'y']);

        assert.strictEqual(tokenizer.hasToken('x'), true);
        assert.strictEqual(tokenizer.hasToken('y'), true);
        assert.strictEqual(tokenizer.hasToken('z'), false);
    });

    test('getVocabulary returns a Vocabulary object after training', () => {
        const tokenizer = new BPETokenizer("abc", 10);
        tokenizer.train("abc", 1);
        const vocab = tokenizer.getVocabulary();
        assert.ok(vocab instanceof Vocabulary);
        assert.ok(vocab.size > 0);
    });

    test('getVocabulary throws when tokenizer is not trained yet', () => {
        const tokenizer = new BPETokenizer("abc", 10);
        assert.throws(
            () => tokenizer.getVocabulary(),
            /nog niet getraind/
        );
    });

    test('getTokenIndex throws when tokenizer is not trained yet', () => {
        const tokenizer = new BPETokenizer("abc", 10);
        assert.throws(
            () => tokenizer.getTokenIndex('a'),
            /nog niet getraind/
        );
    });

    test('hasToken throws when tokenizer is not trained yet', () => {
        const tokenizer = new BPETokenizer("abc", 10);
        assert.throws(
            () => tokenizer.hasToken('a'),
            /nog niet getraind/
        );
    });

    test('countPairs counts adjacent tokens correctly', () => {
        const tokenizer = new BPETokenizer('abc', 10);
        const pairs = tokenizer.countPairs(['a', 'b', 'a']);

        // 'ab' appears once, 'ba' appears once
        assert.strictEqual(pairs['ab'], 1);
        assert.strictEqual(pairs['ba'], 1);
        assert.strictEqual(pairs['aa'], undefined);
    });
});