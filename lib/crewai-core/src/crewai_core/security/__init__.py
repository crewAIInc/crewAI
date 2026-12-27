"""Path, archive, and URL checks shared by the CrewAI packages.

``safe_requests`` and ``ssrf_adapter`` need ``requests``, which crewai-core does
not install: a package that fetches through them declares it.
"""
