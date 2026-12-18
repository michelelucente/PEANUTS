#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mar 30 2022

@author Tomas Gonzalo <tomas.gonzalo@kit.edu>
"""

import os
import re
import sys
import numpy as np

def get_git_tag():
  """
  Get the git tag
  """

  try:
    import git
  except:
    print("Warning! Package `gitpython` missing, so could not get git tag. The version displayed might be incorrect.")
    return "v1.2"

  repo = git.Repo(os. getcwd())
  tags = sorted(repo.tags, key=lambda t: t.commit.committed_datetime)
  latest_tag = tags[-1]
  return str(latest_tag)

def print_banner():

  """
  Print banner for the program
  """

  banner =  "Propagation and Evolution of Active NeUTrinoS (PEANUTS) \n"\
            "================================\n\n"\
            "Created by:\n"\
            "   Michele Lucente (michele.lucente@unibo.it)\n"\
            "   Tomas Gonzalo   (tomas.gonzalo@kit.edu)\n\n"\
            "PEANUTS "+get_git_tag()+" is open source and under the terms of the GPL-3 license.\n\n"\
            "Documentation and details for PEANUTS can be found at\n"\
            "T. Gonzalo and M. Lucente, arXiv:2303.15527\n\n"\
            "==========================================\n"

  print(banner)

def print_inputs(settings):
  """
  Print input values and options
  """

  inputs = ""

  if settings.vacuum:
    inputs += "\n"\
              "Computing vacuum oscillation probabilities with values\n\n"
    if not settings.antinu:
        inputs += \
             "Neutrino state           : " + str(settings.nustate) + "\n"
    else:
      inputs += \
             "Antineutrino state       : " + str(settings.nustate) + "\n"
    inputs += \
             "Basis                    : " + settings.basis + "\n"\
             "theta_{12}               : " + str(settings.theta12) + "\n"\
             "theta_{13}               : " + str(settings.theta13) + "\n"\
             "theta_{23}               : " + str(settings.theta23) + "\n"\
             "delta_CP                 : " + str(settings.delta) + "\n"\
             "Delta m_{21}^2           : " + str(settings.dm21) + " eV^2\n"
    if settings.dm3l > 0:
      inputs += \
             "Delta m_{31}^2           : " + str(settings.dm3l) + " eV^2\n"
    else:
      inputs += \
             "Delta m_{32}^2           : " + str(settings.dm3l) + " eV^2\n"
    inputs += \
             "Energy                   : " + str(settings.energy) + " MeV\n"\
             "Baseline                 : " + str(settings.baseline) + " km\n"

  if settings.solar:
    inputs += "\n"\
              "Computing the "
    if settings.probabilities:
      inputs += "probabilities "
      if settings.distorted_spectrum or settings.undistorted_spectrum:
        inputs += "and the "
    if settings.distorted_spectrum:
      inputs += "distorted spectrum "
    elif settings.undistorted_spectrum:
      inputs += "undistorted spectrum "
    inputs += "on the surface of the Sun with values\n\n"\
             "theta_{12}               : " + str(settings.theta12) + "\n"\
             "theta_{13}               : " + str(settings.theta13) + "\n"\
             "theta_{23}               : " + str(settings.theta23) + "\n"\
             "delta_CP                 : " + str(settings.delta) + "\n"\
             "Delta m_{21}^2           : " + str(settings.dm21) + " eV^2\n"
    if settings.dm3l > 0:
      inputs += \
             "Delta m_{31}^2           : " + str(settings.dm3l) + " eV^2\n"
    else:
      inputs += \
             "Delta m_{32}^2           : " + str(settings.dm3l) + " eV^2\n"
    inputs += \
             "Energy                   : " + str(settings.energy) + " MeV\n"\
             "Neutrino fraction        : " + settings.fraction + "\n"
    if settings.solar_file is not None:
      inputs += "Solar model              : " + settings.solar_file + "\n"

  if settings.earth :
    inputs += "\n"\
              "Computing the probability on Earth with values\n\n"
    if not settings.solar:
      if not settings.antinu:
        inputs += \
             "Neutrino state           : " + str(settings.nustate) + "\n"
      else:
        inputs += \
             "Antineutrino state       : " + str(settings.nustate) + "\n"
      inputs += \
             "Basis                    : " + settings.basis + "\n"\
             "theta_{12}               : " + str(settings.theta12) + "\n"\
             "theta_{13}               : " + str(settings.theta13) + "\n"\
             "theta_{23}               : " + str(settings.theta23) + "\n"\
             "delta_CP                 : " + str(settings.delta) + "\n"\
             "Delta m_{21}^2           : " + str(settings.dm21) + " eV^2\n"
      if settings.dm3l > 0:
        inputs += \
             "Delta m_{31}^2           : " + str(settings.dm3l) + " eV^2\n"
      else:
        inputs += \
             "Delta m_{32}^2           : " + str(settings.dm3l) + " eV^2\n"
    inputs += \
             "Energy                   : " + str(settings.energy) + " MeV\n"

    if not settings.exposure:
      inputs += \
             "Nadir angle              : " + str(settings.eta) + " rad\n"
    else:
      if settings.latitude != -1:
        inputs += \
             "Latitude                 : " + str(settings.latitude) + "\N{DEGREE SIGN}\n"
      inputs += \
             "Exposure normalized      : " + str(settings.exposure_normalized) + "\n"\
             "Exposure time            : " + str(settings.exposure_time) + "\n"\
             "Exposure samples         : " + str(settings.exposure_samples) + "\n"
      if settings.exposure_file is not None:
        inputs += \
             "Exposure file            : " + settings.exposure_file + "\n"\
             "Exposure angle           : " + settings.exposure_angle + "\n"

    inputs += \
             "Depth                    : " + str(settings.depth) + " m\n"\
             "Evolution method         : " + settings.evolution + "\n"
    if settings.density_file is not None:
      inputs += \
             "Earth density            : " + settings.density_file + "\n"


  if not settings.vacuum and not settings.solar and not settings.earth:
    print("Error: Unknown mode.")
    exit()

  print(inputs)


_NEGATIVE_NUMBER = re.compile(r"-(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")

def parse_args(parser, argv=None):
  """
  parse_args(parser, argv) is parser.parse_args(argv) for the command-line programs, with negative
  numbers accepted as positional arguments (e.g. DeltamSq3l = -2.49e-3 for inverted ordering).
  optparse reads any argument that starts with a dash as a cluster of options and rejects it
  ("no such option: -2"); here a negative number is shielded with a leading blank before the
  parsing and restored afterwards. Every other argument that starts with a dash is still an option.
  - parser: the OptionParser of the program
  - argv: the list of arguments (def. sys.argv[1:])
  """

  argv = sys.argv[1:] if argv is None else list(argv)
  shielded = [" " + a if _NEGATIVE_NUMBER.fullmatch(a) else a for a in argv]
  options, args = parser.parse_args(shielded)

  return options, [a.strip() for a in args]


def get_comma_separated_floats(option, opt, value, parser):
  """
  Get an argument from the argparser with
  comma-separated values and make a
  list of complex numbers
  """
  try:
    setattr(parser.values, option.dest, [complex(x) for x in value.split(',')])
  except ValueError:
    print("Error: Wrong format for neutrino state")
    exit()


def intersection(i1,*intervals):
  """
  Compute the intersection of some intervals
  """

  if len(intervals) == 0:
    return i1

  elif len(intervals) == 1:

    if len(i1) == 0 or len(intervals[0]) == 0:
      return []

    minimum = np.max([intervals[0][0], i1[0]])
    maximum = np.min([intervals[0][1], i1[1]])

    if minimum > maximum:
      return []
    else:
      return [minimum, maximum]

  else:

    temp_int = i1
    for interval in intervals:
      temp_int = intersection(temp_int, interval)

    return temp_int
