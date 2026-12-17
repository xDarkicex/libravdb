//go:build !windows

package main

import "time"

type timerStamp time.Time

func startTimer() timerStamp { return timerStamp(time.Now()) }

func elapsedSince(start timerStamp) time.Duration { return time.Since(time.Time(start)) }
