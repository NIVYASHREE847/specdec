# Python basics (written by the project team)

## Loops in Python
A for loop repeats code for each item: for i in range(3): runs with i = 0, 1, 2. The end value of range is not included.
A while loop repeats as long as its condition is true. Change the condition inside the loop, or it never ends.
break leaves the loop. continue jumps to the next round.
Common mistake: range(1, 5) stops at 4.

## Functions in Python
def add(a, b): starts a function. return gives the result back to the caller. A function without return gives None.
print only shows a value on the screen; it does not return it.
Common mistake: printing the result inside the function, then using the function's value, which is None.

## Lists in Python
A list keeps items in order: marks = [70, 85, 90]. The first item is marks[0], the last is marks[-1].
append adds one item. len gives the length. marks[1:3] is a slice with items 1 and 2.
IndexError means the index is outside the list. Valid indexes run from 0 to len(marks) - 1.
Common mistake: b = a does not copy a list. Use b = a.copy().

## Dictionaries in Python
A dictionary maps keys to values: age = {"Asha": 20}. Read with age["Asha"]. A missing key raises KeyError.
age.get("Ravi", 0) returns 0 when the key is missing. for name, value in age.items(): visits every pair.

## Recursion in Python
A recursive function calls itself on a smaller problem. It needs a base case that stops the calls.
Example: factorial(0) is 1, and factorial(n) is n * factorial(n - 1).
RecursionError usually means the base case is missing or never reached.

## Strings in Python
Strings cannot be changed in place; methods return a new string. s.lower() gives small letters, s.strip() removes outer spaces.
s[::-1] is the string reversed. A palindrome reads the same in both directions, so compare s with s[::-1].
input() always returns a string. Use int(input()) for a whole number.

## Python errors
Read the last line of the error first: it names the error type. The lines above show where it happened.
SyntaxError: the code is not valid Python, often a missing colon, bracket or quote.
IndentationError: the spaces at the start of a line do not match. NameError: the name was never defined or is misspelled.
TypeError: an operation got the wrong type, for example "3" + 4. ValueError: right type, unusable value, for example int("abc").
